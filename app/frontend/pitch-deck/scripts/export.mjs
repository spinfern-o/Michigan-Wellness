// Screenshots every slide to shots/ and exports pitch-deck.pdf. Run `npm run preview` first.
import { chromium } from 'playwright'
import { mkdirSync } from 'node:fs'

const URL = process.argv[2] || 'http://localhost:4173/'
const browser = await chromium.launch()
const page = await browser.newPage({ viewport: { width: 1920, height: 1080 } })
const errors = []
page.on('console', (m) => m.type() === 'error' && errors.push(m.text()))
page.on('pageerror', (e) => errors.push(e.message))

mkdirSync('shots', { recursive: true })
await page.goto(URL + '#/0')
await page.evaluate(() => document.fonts.ready)
for (let i = 0; i < 14; i++) {
  await page.goto(URL + `#/${i}`)
  await page.waitForTimeout(700)
  // flag any element whose content spills past the 1080px slide
  const overflow = await page.evaluate(() => {
    const s = document.querySelector('section'); const b = s.getBoundingClientRect()
    return [...s.querySelectorAll('.slide-enter *, footer')].some((el) => { const r = el.getBoundingClientRect(); return r.bottom > b.bottom + 1 || r.right > b.right + 1 })
  })
  if (overflow) errors.push(`slide ${i}: content overflows`)
  await page.screenshot({ path: `shots/slide-${String(i).padStart(2, '0')}.png` })
}
await page.keyboard.press('n'); await page.waitForTimeout(500)
await page.screenshot({ path: 'shots/notes.png' })

await page.goto(URL + '?print')
await page.evaluate(() => document.fonts.ready)
await page.pdf({ path: 'pitch-deck.pdf', width: '1920px', height: '1080px', printBackground: true })
await browser.close()
console.log(errors.length ? errors.join('\n') : 'OK: 14 slides, no errors, no overflow')
