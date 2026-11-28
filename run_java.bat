@echo off
set "JAVA_BIN=C:\Program Files\Java\jdk-21.0.10\bin"
set "ROOT_DIR=%~dp0"
cd /d "%ROOT_DIR%java_core"

echo [*] Compiling Java DL Foundations Core...
if not exist "bin" mkdir "bin"
"%JAVA_BIN%\javac.exe" -d "bin" src\main\java\com\warehouse\dl\*.java
if %ERRORLEVEL% NEQ 0 (
    echo [ERROR] Java compilation failed!
    cd /d "%ROOT_DIR%"
    exit /b %ERRORLEVEL%
)

echo [*] Running Java DL Foundations Core...
"%JAVA_BIN%\java.exe" -cp "bin" com.warehouse.dl.Main
cd /d "%ROOT_DIR%"
