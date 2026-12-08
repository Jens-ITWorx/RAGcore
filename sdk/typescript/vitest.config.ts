import { defineConfig } from "vitest/config";

export default defineConfig({
  test: {
    include: ["../../tests/contract/sdk/typescript/**/*.test.ts"],
    environment: "node",
  },
});
