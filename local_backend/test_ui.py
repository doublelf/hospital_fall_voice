#!/usr/bin/env python3
"""
mefall 前端 + 通话功能自动化验收 (Playwright + Chromium).

用法:
    python3 test_ui.py [BASE_URL] [--insecure]
    BASE_URL 默认 https://127.0.0.1:8443   (HTTPS, 浏览器麦克风需要安全上下文)
    传 http://... 会跳过麦克风相关断言 (非安全上下文)

依赖:
    pip install playwright && playwright install chromium
    或直接用系统 chromium (脚本会自动探测 /usr/bin/chromium)

注意: 证书是自签的, 脚本已自动 ignore_https_errors.
"""
import json
import sys
import time
import urllib.request

from playwright.sync_api import sync_playwright

BASE = "http://127.0.0.1:8000"
for i, a in enumerate(sys.argv):
    if a and not a.startswith("--") and i > 0:
        BASE = a
        break

PASS, FAIL = [], []


def check(name, cond, detail=""):
    (PASS if cond else FAIL).append(name)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}" + (f"  -- {detail}" if detail else ""))


def api_stats():
    try:
        with urllib.request.urlopen(BASE.replace("https://", "http://").replace("8443", "8000")
                                    + "/api/call_stats", timeout=3) as r:
            return json.load(r)
    except Exception:
        return {}


def find_chromium():
    import os
    for p in ("/usr/bin/chromium", "/usr/bin/chromium-browser", "/usr/bin/google-chrome"):
        if os.path.exists(p):
            return p
    return None


def main():
    exe = find_chromium()
    if exe:
        launch = {"executable_path": exe}
    else:
        launch = {}
    launch["args"] = [
        "--no-sandbox", "--ignore-certificate-errors",
        "--use-fake-ui-for-media-stream", "--use-fake-device-for-media-stream",
    ]

    with sync_playwright() as p:
        browser = p.chromium.launch(**launch)
        ctx = browser.new_context(ignore_https_errors=True)
        page = ctx.new_page()
        page.set_viewport_size({"width": 1600, "height": 1000})

        errors = []
        page.on("console", lambda m: errors.append(m.text) if m.type == "error" else None)
        page.on("pageerror", lambda e: errors.append(f"PAGEERROR: {e}"))

        print("\n=== T1 加载页面 + 无 JS 错误 ===")
        page.goto(BASE, wait_until="networkidle")
        page.wait_for_timeout(1500)
        check("标题存在", page.locator("title").count() > 0)
        real = [e for e in errors if "favicon" not in e.lower()]
        check("无 JS console 错误", len(real) == 0, "; ".join(real[:3]))

        print("\n=== T2 双页面切换 (Hash 路由) ===")
        page.click('.nav-tabs button[data-page="video"]')
        page.wait_for_timeout(400)
        check("hash=#video", page.evaluate("location.hash") == "#video")
        check("video 页可见", page.locator('.page[data-page="video"]').is_visible())
        check("inference 页隐藏", page.locator('.page[data-page="inference"]').is_hidden())
        page.click('.nav-tabs button[data-page="inference"]')
        page.wait_for_timeout(400)
        check("hash=#inference", page.evaluate("location.hash") == "#inference")
        check("inference 页可见", page.locator('.page[data-page="inference"]').is_visible())

        print("\n=== T3 Hash 直达 ===")
        page.goto(BASE + "/#video", wait_until="networkidle")
        page.wait_for_timeout(800)
        check("#video 直达可见", page.locator('.page[data-page="video"]').is_visible())
        page.goto(BASE + "/#inference", wait_until="networkidle")
        page.wait_for_timeout(800)
        check("#inference 直达可见", page.locator('.page[data-page="inference"]').is_visible())

        print("\n=== T4 折叠区展开/收起 ===")
        heads = page.locator(".collapse-head")
        check("折叠区 >=3", heads.count() >= 3, f"count={heads.count()}")
        first = heads.first
        bid = first.get_attribute("data-target")
        body = page.locator(f"#{bid}")
        check("初始收起", body.is_hidden())
        first.click()
        page.wait_for_timeout(300)
        check("点击展开", body.is_visible())
        check("按钮带 open class", "open" in (first.get_attribute("class") or ""))
        first.click()
        page.wait_for_timeout(300)
        check("再次收起", body.is_hidden())

        print("\n=== T5 Chart 展开后初始化 ===")
        ch = page.locator('.collapse-head[data-target="chart-card"]')
        if ch.count():
            ch.click()
            page.wait_for_timeout(1300)
            st = page.evaluate("""() => {
                try { return {ok: typeof chart !== 'undefined' && !!chart.options,
                             w: chart.width, h: chart.height}; }
                catch (e) { return {ok: false, err: e.message}; }
            }""")
            check("chart 实例化", st.get("ok") is True, json.dumps(st))
            check("canvas 非零尺寸", bool(st.get("w", 0) > 0 and st.get("h", 0) > 0),
                  f"{st.get('w')}x{st.get('h')}")
            # 复原: 收起图表区, 后续 T7 断言"默认全部收起"才成立
            ch.click()
            page.wait_for_timeout(300)
            check("图表区可收起", page.locator("#chart-card").is_hidden())
        else:
            check("chart 折叠区存在", False)

        print("\n=== T6 Hero 告警区 ===")
        page.wait_for_timeout(800)
        fc = page.locator("#hero-fall-count").inner_text().strip()
        vc = page.locator("#hero-voice-count").inner_text().strip()
        check("跌倒计数有值", fc.isdigit(), f"count={fc}")
        check("语音计数有值", vc.isdigit(), f"count={vc}")
        check("跌倒 hero 条目渲染", page.locator("#hero-fall-list .hero-item").count() > 0)
        check("语音 hero 条目渲染", page.locator("#hero-voice-list .hero-item").count() > 0)
        broken = page.evaluate("""() => [...document.querySelectorAll('#hero-fall-list img')]
            .filter(i => i.complete && i.naturalWidth === 0).length""")
        check("hero 缩略图全部加载成功", broken == 0, f"broken={broken}")
        check("hero 语音播放器存在", page.locator("#hero-voice-list audio").count() > 0)

        print("\n=== T7 详情区默认收起 + 位置 ===")
        vis = page.evaluate("() => [...document.querySelectorAll('.collapse-body')].filter(x => !x.hidden).length")
        check("详情区默认收起", vis == 0, f"open={vis}")
        check("详情区在 hero 下方", page.evaluate("""() => {
            const h = document.querySelector('.alert-hero').getBoundingClientRect();
            const c = document.querySelector('.collapse-group').getBoundingClientRect();
            return h.bottom <= c.top + 2; }"""))

        print("\n=== T8 视频页布局 ===")
        page.click('.nav-tabs button[data-page="video"]')
        page.wait_for_timeout(700)
        check("视频 canvas 可见", page.locator("#live-video").is_visible())
        check("通话面板可见", page.locator(".call-panel").is_visible())
        r = page.evaluate("""() => {
            const v = document.querySelector('.video-main').getBoundingClientRect().width;
            const c = document.querySelector('.call-panel').getBoundingClientRect().width;
            return {v: Math.round(v), c: Math.round(c), ok: v > c * 1.5}; }""")
        check("视频区宽于通话栏", r["ok"], json.dumps(r))

        print("\n=== T9 通话面板 UI ===")
        for eid in ["call-connect", "call-mic", "call-speaker", "call-hangup", "call-state",
                    "edge-status", "call-level", "call-log-list", "call-rx-kb",
                    "call-voice-state", "edge-dot"]:
            check(f"#{eid} 存在", page.locator(f"#{eid}").count() > 0)
        check("初始状态=未连接", page.locator("#call-state").inner_text().strip() == "未连接")
        check("初始 class=tag idle", "idle" in (page.locator("#call-state").get_attribute("class") or ""),
              page.locator("#call-state").get_attribute("class"))
        check("麦克风初始禁用", page.locator("#call-mic").is_disabled())
        check("挂断初始禁用", page.locator("#call-hangup").is_disabled())

        print("\n=== T10 安全上下文 / 麦克风 ===")
        secure = page.evaluate("() => window.isSecureContext")
        has_md = page.evaluate("() => !!(navigator.mediaDevices && navigator.mediaDevices.getUserMedia)")
        if secure and has_md:
            check("isSecureContext=true", secure is True)
            check("mediaDevices 可用", has_md is True)
            page.click("#call-connect")
            page.wait_for_timeout(3500)
            check("状态=已连接", page.locator("#call-state").inner_text().strip() == "已连接",
                  page.locator("#call-state").inner_text().strip())
            mic = page.evaluate("""() => ({
                tracks: call.stream ? call.stream.getAudioTracks().length : 0,
                rate: call.ctx ? call.ctx.sampleRate : 0,
                worklet: !!call.worklet,
                tx: call.txFrames })""")
            check("麦克风流已建立", mic["tracks"] > 0, json.dumps(mic))
            check("AudioContext=16kHz", mic["rate"] == 16000, json.dumps(mic))
            check("使用 AudioWorklet", mic["worklet"] is True, json.dumps(mic))
            check("已发送音频帧", mic["tx"] > 0, f"tx={mic['tx']}")

            print("\n=== T11 静音 / 扬声器 / 挂断 ===")
            page.wait_for_timeout(400)
            page.evaluate("() => { window.__t = call.txFrames; }")
            page.wait_for_timeout(2000)
            rate_on = page.evaluate("() => call.txFrames - window.__t") / 2.0
            page.click("#call-mic")
            page.wait_for_timeout(400)
            page.evaluate("() => { window.__t = call.txFrames; }")
            page.wait_for_timeout(2000)
            rate_off = page.evaluate("() => call.txFrames - window.__t") / 2.0
            check("未静音持续发帧", rate_on > 20, f"{rate_on:.1f} 帧/秒")
            check("静音后停止发帧", rate_off < 1, f"{rate_off:.1f} 帧/秒")
            page.click("#call-speaker")
            page.wait_for_timeout(200)
            check("扬声器可关闭", page.evaluate("() => call.speakerOn") is False)
            page.click("#call-speaker")
            page.wait_for_timeout(200)
            check("扬声器可恢复", page.evaluate("() => call.speakerOn") is True)
            page.click("#call-hangup")
            page.wait_for_timeout(900)
            check("挂断后状态=已断开", page.locator("#call-state").inner_text().strip() == "已断开")
            check("挂断后麦克风释放", page.evaluate("() => !call.stream") is True)
            check("开始按钮恢复可用", not page.locator("#call-connect").is_disabled())
        else:
            check("非安全上下文 -> 显示 HTTPS 引导", page.locator("#call-secure-hint").is_visible())
            check("提示里给出 https 链接", "8443" in page.locator("#call-secure-hint").inner_text())

        print("\n=== T12 状态元素填充 ===")
        for eid, num in [("fps-loop", False), ("fps-npu", False), ("alert-count", True),
                         ("voice-count", True), ("person-count", True), ("event-count", True)]:
            t = page.locator(f"#{eid}").inner_text().strip()
            check(f"#{eid} 有效", (t.isdigit() if num else t != ""), f"value={t}")
        ws_state = page.locator("#ws-status").inner_text().strip()
        check("告警 WS 已连接", ws_state == "connected", f"ws-status={ws_state}")

        print("\n=== T13 全程无 JS 错误 ===")
        real = [e for e in errors if "favicon" not in e.lower()]
        check("无 console/page 错误", len(real) == 0, "; ".join(real[:3]))

        ctx.close()
        browser.close()

    print("\n" + "=" * 56)
    print(f"  PASS: {len(PASS)}   FAIL: {len(FAIL)}")
    if FAIL:
        print("  失败项:")
        for f in FAIL:
            print("    - " + f)
    print("=" * 56)
    return 1 if FAIL else 0


if __name__ == "__main__":
    sys.exit(main())
