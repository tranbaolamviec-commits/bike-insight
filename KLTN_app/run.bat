@echo off
cd /d "%~dp0"
python -m pip install -r requirements.txt
python -m streamlit run app.py --theme.base dark --theme.primaryColor "#2dd4a7" --theme.backgroundColor "#121416" --theme.secondaryBackgroundColor "#1f2427" --theme.textColor "#e8ecea"
pause
