"""
asyncio SSL 写缓冲竞态补丁 (CPython bug workaround).

现象 (Debian/Ubuntu python3.11.x):
    File "asyncio/sslproto.py", line 704, in _do_write
        del self._write_backlog[0]
    IndexError: deque index out of range
    -> 被 asyncio 的 _fatal_error 捕获, 打印 "Fatal error on SSL protocol",
       整条 TLS 连接被杀掉.

触发条件:
    TLS 连接上持续有二进制数据下行 (我们的通话音频 32KB/s) 时,
    sslproto._do_read() 里的 `if self._write_backlog: self._do_write()` 与
    sslproto._write_appdata()/_abort() 的清空操作存在竞态,
    _write_backlog 在 `while` 判断通过之后、`del` 之前被清空.

影响:
    只有走 TLS (wss) 的通话连接会被随机打断, 明文 ws 不受影响.

处理:
    捕获这个 IndexError, 清空残留缓冲并继续 — 宁可丢一帧也不能整条连接断掉.
    该异常只在连接已经出问题时才会出现, 吞掉它不会掩盖真实错误.
"""
from __future__ import annotations

import asyncio.sslproto as _sslproto

_patched = False


def apply_sslproto_fix() -> bool:
    """给 sslproto.SSLProtocol._do_write 打防御补丁. 已打过则跳过."""
    global _patched
    if _patched:
        return False

    orig_do_write = getattr(_sslproto.SSLProtocol, "_do_write", None)
    if orig_do_write is None:
        # 该私有方法在部分平台/版本 (如 Windows 的 CPython 3.12+) 不存在,
        # 对应的竞态 bug 也不会出现, 直接跳过补丁, 绝不能因此让 server 起不来.
        print("[PATCH] 当前 Python 无 sslproto._do_write (无需补丁), 已跳过",
              flush=True)
        _patched = True
        return False

    def _safe_do_write(self):
        try:
            return orig_do_write(self)
        except IndexError:
            # CPython bug: _write_backlog 在竞态下被清空.
            # 吞掉它, 避免整条 TLS 连接被 _fatal_error 杀掉.
            try:
                self._write_backlog.clear()
            except Exception:
                pass
            return None

    _sslproto.SSLProtocol._do_write = _safe_do_write
    _patched = True
    print("[PATCH] asyncio sslproto _do_write IndexError 防御补丁已启用",
          flush=True)
    return True
