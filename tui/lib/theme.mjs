// ink's own look: ink on paper. Monochrome only - white/greys on black, the "wet ink" accent is pure
// white with bold, emphasis comes from shade + weight, never hue. Glyphs and weights carry meaning
// (✓/✗ shapes, ▸ result rows, ↳ connectors); nothing is colour-coded. INK_THEME=light keeps a paper-light
// variant (still monochrome). Values are hex strings usable by both Ink's <Text color=…> and chalk.hex().
const dark = {
  name: 'dark',
  accent: '#FFFFFF',      // wet ink: bold white is the only accent
  accentLight: '#D9D9D9',
  text: '#E6E6E6',
  dim: '#8C8C8C',
  faint: '#565656',
  ok: '#EDEDED',
  err: '#9E9E9E',
  warn: '#CFCFCF',
  info: '#8C8C8C',
  code: '#C6C6C6',
  link: '#B4B4B4',
  plan: '#FFFFFF',        // plan mode: blank paper
  auto: '#FFFFFF',        // auto mode: full ink
  safe: '#8C8C8C',
  userBg: '#2E2E2E',
  addBg: '#3A3A3A',
  delBg: '#232323',
  addBgDim: '#2F2F2F',
  delBgDim: '#262626',
  addFg: '#EDEDED',
  delFg: '#A6A6A6',
  bash: '#D8D8D8',
  border: '#B4B4B4',
  hl: { keyword: '#FFFFFF', built_in: '#D6D6D6', type: '#D6D6D6', literal: '#C2C2C2', number: '#C8C8C8',
        string: '#A6A6A6', regexp: '#A6A6A6', comment: '#565656', meta: '#E2E2E2', title: '#FFFFFF',
        function: '#F0F0F0', attr: '#C2C2C2', attribute: '#C2C2C2', variable: '#E2E2E2', params: '#AFAFAF',
        symbol: '#C8C8C8', tag: '#E2E2E2', name: '#E2E2E2', selector: '#D8D8D8', property: '#C8C8C8',
        subst: '#C0C0C0', addition: '#EDEDED', deletion: '#9C9C9C', section: '#FFFFFF', operator: '#B2B2B2' },
};

const light = {
  ...dark,
  name: 'light',
  accent: '#111111',      // ink on paper: black
  accentLight: '#3C3C3C',
  text: '#1C1C1C',
  dim: '#5A5A5A',
  faint: '#9A9A9A',
  ok: '#202020',
  err: '#6E6E6E',
  warn: '#4A4A4A',
  code: '#3A3A3A',
  link: '#4A4A4A',
  plan: '#000000',
  auto: '#000000',
  safe: '#5A5A5A',
  userBg: '#E8E8E8',
  addBg: '#DCDCDC',
  delBg: '#F2F2F2',
  addBgDim: '#EAEAEA',
  delBgDim: '#F6F6F6',
  addFg: '#161616',
  delFg: '#585858',
  bash: '#262626',
  border: '#7A7A7A',
  hl: { keyword: '#000000', built_in: '#3A3A3A', type: '#3A3A3A', literal: '#444444', number: '#3C3C3C',
        string: '#525252', regexp: '#525252', comment: '#969696', meta: '#222222', title: '#000000',
        function: '#101010', attr: '#404040', attribute: '#404040', variable: '#242424', params: '#4A4A4A',
        symbol: '#383838', tag: '#242424', name: '#242424', selector: '#2E2E2E', property: '#383838',
        subst: '#404040', addition: '#161616', deletion: '#6E6E6E', section: '#000000', operator: '#4E4E4E' },
};

export function getTheme(name = process.env.INK_THEME) {
  return String(name || '').toLowerCase() === 'light' ? light : dark;
}
