import { useEffect, useState } from "react";
import { getVersion } from "@tauri-apps/api/app";

let cachedVersion: string | null = null;
let versionPromise: Promise<string> | null = null;

function isTauriRuntime(): boolean {
  return (
    typeof window !== "undefined" &&
    ("__TAURI_INTERNALS__" in window || "__TAURI__" in window)
  );
}

function loadAppVersion(): Promise<string> {
  if (cachedVersion !== null) {
    return Promise.resolve(cachedVersion);
  }
  if (!isTauriRuntime()) {
    return Promise.resolve("");
  }
  if (!versionPromise) {
    versionPromise = getVersion()
      .then((version) => {
        cachedVersion = version;
        return version;
      })
      .catch(() => {
        versionPromise = null;
        return "";
      });
  }
  return versionPromise;
}

export function useAppVersion(): string {
  const [version, setVersion] = useState<string>(cachedVersion ?? "");

  useEffect(() => {
    if (cachedVersion !== null) {
      setVersion(cachedVersion);
      return;
    }
    let active = true;
    void loadAppVersion().then((v) => {
      if (active && v) {
        setVersion(v);
      }
    });
    return () => {
      active = false;
    };
  }, []);

  return version;
}
