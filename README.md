# Well-being Resource Finder (Michigan theme)

A redesign of the quiz prototype styled after the U-M Well-Being Collective website (cream page, navy blocks, maize accents, square corners), with a faithful SVG recreation of the Model of Well-being flower that people click to choose petals, and animated transitions between questions.

## Run it on your computer
1. Download this whole `michigan-quiz` folder (keep the `css` and `js` folders next to `index.html`).
2. Double-click `index.html`. It opens in your browser. No install or build step.

It works offline too. Without internet the fonts (Source Sans 3 and Oswald, close matches to the Collective site) fall back to system fonts.

## What's where
- `index.html`: page shell (top bar, "Need help now?", Reviewer mode).
- `js/content.js`: every question, option, resource, crisis line, scoring weight and sample case, unchanged from the original prototype, plus the petal colors. Edit content here.
- `js/app.js`: logic, rendering and animations.
- `css/styles.css`: the Well-Being Collective look.

## Notes for reviewers
- The flower is redrawn from the official graphic (shape, colors and overlaps). Which dimension belongs to which petal is a guess based on the order the U-M page lists them; confirm it with the Model of Well-being team and adjust `PETAL_COLOR` in `js/content.js`.
- The block M in the header (home screen only) is a stand-in drawing. Swap in the official file from brand.umich.edu before any public use. The Collective's own wordmark is not reproduced.
- Role, Q3 and Q5 move on by themselves a moment after you pick (Back always works). Q2 and Q4 allow several picks, so they wait for Next.
- Animations turn into simple fades when the computer's "reduce motion" setting is on.
- Nothing typed or chosen is saved or sent anywhere.
