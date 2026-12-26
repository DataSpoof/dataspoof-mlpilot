# Languages

The Console's language picker (in the header and on the sign-in page) offers these languages:

| Language | Covered |
|---|---|
| English | everything |
| हिन्दी (Hindi) | navigation, sign-in, Home, Quick Start, Solutions |
| मराठी (Marathi) | navigation, sign-in and the main actions |
| தமிழ் (Tamil) | navigation, sign-in and the main actions |

How it works:

- Text that isn't translated yet shows in English, so every language is usable.
- The choice is remembered in the browser.
- Data, column names and model output are never translated.

## Adding or improving a language

The translations are in `console/src/lib/i18n.tsx`. The English text is the key.

1. Add the language to `LANGS`.
2. Add a dictionary to `DICT`.
3. Wrap new UI text in `t("...")`.

**Have a native speaker review a language before you put it in front of customers.** Business and technical
terms (dataset, deployment, drift) are often clearer left in English or transliterated than translated
word for word.
