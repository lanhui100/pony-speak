import { test, expect } from "@playwright/test";

test.describe("Pony Speak App", () => {
  test("dev server responds", async ({ page }) => {
    const response = await page.goto("/");
    expect(response?.status()).toBe(200);
  });

  test("page has html structure and root container", async ({ page }) => {
    // Provide a minimal Tauri OS plugin global stub when running against plain
    // Vite dev server (no Tauri runtime host) so main.tsx module init does not throw.
    await page.addInitScript(() => {
      const w = window as unknown as Record<string, unknown>;
      if (!w.__TAURI_OS_PLUGIN_INTERNALS__) {
        w.__TAURI_OS_PLUGIN_INTERNALS__ = { platform: "linux" };
      }
    });

    await page.goto("/");

    const html = await page.content();
    expect(html).toContain("<html");
    expect(html).toContain("<body");
    await expect(page.locator("#root")).toBeAttached();
  });
});
