# Acton AI brand kit

One brand for the desktop app, the terminal chat and the website. Direction: "Record with receipts", picked on 2026-12-25. `tokens.json` is the source for every value below.

## Logo

- **Wordmark**: ACTON AI in the terminal banner's block letters, drawn as squares. `wordmark-on-light.svg`, `wordmark-on-dark.svg`, and `wordmark-one-color.svg` (takes the text color). ACTON is violet, AI is the text color. It is never typed in a font.
- **Mark**: the wordmark's letter A. `icon.svg` is the app icon and favicon (white A on a violet tile); `icon-16.png` to `icon-1024.png` are the same at app sizes; `mark-a.svg` is the A alone.
- Keep at least one square of the letter grid clear around both. Scale by whole squares where you can, so the edges stay sharp.
- In the terminal the name is the same letters in half blocks (`src/cli/chat_ui/banner.rs` in acton-ai).

## Color

| Role | Light | Dark | Use |
|---|---|---|---|
| Violet | `#875FFF` | `#875FFF` | Wordmark, icon, marks, meters. Never small text. |
| Violet, deep | `#6D45E8` | `#6D45E8` | Primary button, with white text (5.7:1). |
| Violet as text | `#5B34D6` | `#B3A0FF` | Setup code, turn number, links, inline code. |
| Ground | `#FAFAFB` | `#141318` | The conversation. |
| Sidebar | `#F1F1F4` | `#0F0E13` | Sidebar, title bar, code and diff ground. |
| Surface | `#FFFFFF` | `#1C1B22` | Cards, buttons, the input box. |
| Line | `#D9D9E1` | `#302E3A` | Hairlines. |
| Text | `#17161C` | `#ECEBF2` | |
| Quiet text | `#5D5B6B` | `#A3A0B2` | Labels, times, counts. |
| Passed | `#157A45` | `#5FD08A` | Also added lines, allowed. |
| Failed | `#B8322A` | `#FF8078` | Also a nonzero exit code. |
| Asks | `#8A5A00` | `#E5B84B` | Needs your OK, lost from context. |
| Selected | `#F0ECFF` | `#2E2559` | Ground of a selected row or selected text. |

- Violet `#875FFF` is 256-color 99, so a terminal shows the same violet as the app and the website.
- White text on the brand violet measures 4.1:1 and fails, so buttons use the deep violet. The brand violet is for shapes, not words.
- Every text color is at least 4.5:1 on every ground it sits on.
- State never rests on color alone: passed is a filled square, failed an outlined one, and each has its word.

## Type

- IBM Plex Sans for text, IBM Plex Mono for anything the machine wrote: tool lines, diffs, receipts, ids, the status row. Both are under the SIL Open Font License 1.1 and can ship inside the app.
- The app uses no letter spacing, because GPUI has none.
- Sizes are in `tokens.json` under `type.scale_px`.

## Shape

Corners 3 px, borders 1 px, no shadows, no gradients. The receipt sits between two dashed rules.

## Terminal

The terminal has 16 colors of the person's choosing and the person's own font. Violet 99 is the one fixed color, for the name, the prompt mark and the answer dot. It measures about 4.3:1 on a dark terminal and 3.9:1 on a light one, so it is never used for words. Bold marks what the eye should find, dim marks labels. Cyan as the accent retires.
