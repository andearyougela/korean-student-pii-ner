@echo off
chcp 65001 > nul
title 개인정보 보호 첨삭 도우미 (이 창을 닫으면 데모가 꺼집니다)

rem ---- 이 파일이 있는 폴더로 이동 ----
cd /d "%~dp0"

rem ---- 인터넷 없이도 동작하도록: 모델을 내려받지 않고 이 폴더의 모델만 사용 ----
set HF_HUB_OFFLINE=1
set TRANSFORMERS_OFFLINE=1
set GRADIO_ANALYTICS_ENABLED=False

rem ---- 아나콘다 base 환경 켜기 (설치 위치가 다르면 아래 두 줄 중 맞는 것이 실행됨) ----
if exist "%USERPROFILE%\anaconda3\Scripts\activate.bat" call "%USERPROFILE%\anaconda3\Scripts\activate.bat"
if exist "%USERPROFILE%\miniconda3\Scripts\activate.bat" call "%USERPROFILE%\miniconda3\Scripts\activate.bat"

echo.
echo  데모를 켜는 중입니다... (모델을 불러오는 데 10~20초 걸려요)
echo  잠시 후 브라우저가 자동으로 열립니다. 안 열리면 http://127.0.0.1:7860 을 직접 여세요.
echo.

start "" /b cmd /c "timeout /t 15 > nul & start http://127.0.0.1:7860"
python demo_app.py --model out/stage2_roberta_v3/best

echo.
echo  데모가 종료되었습니다. 위에 오류가 있으면 캡처해 주세요.
pause
