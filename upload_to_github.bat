@echo off
echo ==========================================
echo Connecting to GitHub (chethang1406)
echo ==========================================
echo.
echo Initializing Git...
git init

echo.
echo Adding files...
git add .

echo.
echo Committing files...
git commit -m "Initial commit: Dermal Image Classification System"

echo.
echo Renaming branch to main...
git branch -M main

echo.
echo ==========================================
echo Uploading to GitHub...
echo ==========================================
echo Creating repository 'dermal-classification' and pushing files...
gh repo create dermal-classification --public --source=. --remote=origin --push

if %errorlevel% neq 0 (
    echo.
    echo ======================================================================
    echo ERROR: It seems the GitHub CLI (gh) is not authenticated, not installed,
    echo or a repository with this name already exists.
    echo.
    echo If you just need to login, run 'gh auth login' in your powershell.
    echo.
    echo If you prefer to do it manually:
    echo 1. Go to https://github.com/new and create "dermal-classification"
    echo 2. Run: git remote add origin https://github.com/chethang1406/dermal-classification.git
    echo 3. Run: git push -u origin main
    echo ======================================================================
) else (
    echo.
    echo SUCCESS! Your code has been uploaded to https://github.com/chethang1406/dermal-classification
)

echo.
pause
