# Render from the repo root with the match-brief env active: vhs docs/demo.tape
# The first command calls the Claude API (about $0.02 per render, more if the judge asks for rewrites).
Output docs/demo.gif

Set Shell "powershell"
Set FontSize 16
Set Width 1200
Set Height 700
Set TypingSpeed 50ms

Env PYTHONIOENCODING "utf-8"

Sleep 1s
Type "python -m src.brief 558498"
Enter
Sleep 30s

Type "cls"
Enter
Sleep 500ms
Type "python -m src.factcheck 558498"
Enter
Sleep 6s
