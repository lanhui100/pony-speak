import i18next from "eslint-plugin-i18next";
import pluginDefaults from "eslint-plugin-i18next/lib/options/defaults.js";
import tsParser from "@typescript-eslint/parser";

export default [
  {
    files: ["src/**/*.{ts,tsx}"],
    languageOptions: {
      parser: tsParser,
      parserOptions: {
        ecmaFeatures: {
          jsx: true,
        },
      },
    },
    plugins: {
      i18next,
    },
    rules: {
      // Catch text in JSX that should be translated
      "i18next/no-literal-string": [
        "error",
        {
          markupOnly: true, // Only check JSX content, not all strings
          ignoreAttribute: [
            "className",
            "style",
            "type",
            "id",
            "name",
            "key",
            "data-*",
            "aria-*",
          ], // Ignore common non-translatable attributes
          words: {
            exclude: [
              // eslint-plugin-i18next v6 replaces (does not merge) the default
              // `words.exclude` when provided, so keep the plugin defaults
              // (punctuation/numerals, all-caps tokens, HTML entities, emoji)
              // and add the app's brand name: a proper noun, never translated.
              ...pluginDefaults.words.exclude,
              "Pony Speak",
            ],
          },
        },
      ],
    },
  },
];
