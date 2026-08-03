#!/bin/bash
# ── SessionStart hook — AI Team Factory ────────────────────────────
# ติดตั้งเครื่องมือทำงานให้พร้อมใช้ทุกครั้งที่เปิด session
# (โดยเฉพาะบน Claude Code on the web / ทำงานผ่านไอแพด)
#
# ทำงานเฉพาะบน remote environment (เว็บ) — บนเครื่อง local จะข้ามไป
# ปรับแก้ได้ตามต้องการ
set -euo pipefail

# รันเฉพาะใน remote (Claude Code on the web); local ข้าม
if [ "${CLAUDE_CODE_REMOTE:-}" != "true" ]; then
  exit 0
fi

cd "${CLAUDE_PROJECT_DIR:-.}"

log() { echo "[session-start] $*"; }

# 1) Dependencies ของ dashboard (จำเป็น) — เครื่องมือหลักที่ใช้ผ่านไอแพด
#    หมายเหตุ: --ignore-installed blinker เลี่ยง conflict กับ blinker ของระบบ (debian)
log "ติดตั้ง dependencies ของ dashboard..."
pip install --quiet --ignore-installed blinker -r requirements.txt

# 2) เครื่องมือทดสอบ + ไลบรารีที่รันแบบ headless ได้ (best-effort ไม่บล็อก session)
#    ไลบรารีเดสก์ท็อป/ฮาร์ดแวร์ใน assistant/requirements.txt (PyQt6, opencv,
#    pyautogui, keyboard, pygame, sounddevice) รันบน container headless ไม่ได้ จึงไม่ติดตั้ง
log "ติดตั้งเครื่องมือทดสอบ (pytest + deps ที่รัน headless ได้)..."
pip install --quiet pytest Pillow numpy requests responses anthropic httpx psutil \
  || log "⚠️  เครื่องมือทดสอบบางตัวติดตั้งไม่สำเร็จ (ข้ามได้ ไม่บล็อก session)"

log "✅ พร้อมใช้งาน — dashboard: 'python dashboard.py' (http://localhost:5555)"
log "   ทดสอบ subset ที่รัน headless ได้: 'cd assistant && python -m pytest tests/test_config.py'"
