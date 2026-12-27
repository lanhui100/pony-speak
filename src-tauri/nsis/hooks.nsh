; Terminate all running instances of the app and its transcription worker
; subprocesses (which hold file locks on ggml-vulkan.dll and CPU backend DLLs)
; before NSIS extracts or deletes files.

!macro _PonySpeakKillRunningTree
  nsExec::Exec '"$SYSDIR\taskkill.exe" /F /IM "${MAINBINARYNAME}.exe" /T'
  Pop $0
  ; Give Windows a brief moment to release mapped DLL handles (e.g. ggml-vulkan.dll)
  Sleep 600
!macroend

!macro NSIS_HOOK_PREINSTALL
  !insertmacro _PonySpeakKillRunningTree
!macroend

!macro NSIS_HOOK_PREUNINSTALL
  !insertmacro _PonySpeakKillRunningTree
!macroend
