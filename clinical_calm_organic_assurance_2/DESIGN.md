---
name: Clinical Calm & Organic Assurance
colors:
  surface: '#0a1610'
  surface-dim: '#0a1610'
  surface-bright: '#2f3c35'
  surface-container-lowest: '#05110b'
  surface-container-low: '#121e18'
  surface-container: '#16221c'
  surface-container-high: '#202d26'
  surface-container-highest: '#2b3831'
  on-surface: '#d8e6dc'
  on-surface-variant: '#bdcac0'
  inverse-surface: '#d8e6dc'
  inverse-on-surface: '#27332c'
  outline: '#88948b'
  outline-variant: '#3e4942'
  surface-tint: '#75daa8'
  primary: '#75daa8'
  on-primary: '#003823'
  primary-container: '#52b788'
  on-primary-container: '#00442c'
  inverse-primary: '#006c48'
  secondary: '#a1d1bf'
  on-secondary: '#04382b'
  secondary-container: '#214f41'
  on-secondary-container: '#90bfae'
  tertiary: '#ffb780'
  on-tertiary: '#4e2600'
  tertiary-container: '#e29353'
  on-tertiary-container: '#5e2e00'
  error: '#ffb4ab'
  on-error: '#690005'
  error-container: '#93000a'
  on-error-container: '#ffdad6'
  primary-fixed: '#92f7c3'
  primary-fixed-dim: '#75daa8'
  on-primary-fixed: '#002113'
  on-primary-fixed-variant: '#005235'
  secondary-fixed: '#bcedda'
  secondary-fixed-dim: '#a1d1bf'
  on-secondary-fixed: '#002118'
  on-secondary-fixed-variant: '#214f41'
  tertiary-fixed: '#ffdcc4'
  tertiary-fixed-dim: '#ffb780'
  on-tertiary-fixed: '#2f1400'
  on-tertiary-fixed-variant: '#6f3800'
  background: '#0a1610'
  on-background: '#d8e6dc'
  surface-variant: '#2b3831'
typography:
  headline-xl:
    fontFamily: Space Grotesk
    fontSize: 36px
    fontWeight: '600'
    lineHeight: 44px
    letterSpacing: -0.02em
  headline-xl-mobile:
    fontFamily: Space Grotesk
    fontSize: 28px
    fontWeight: '600'
    lineHeight: 36px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Space Grotesk
    fontSize: 24px
    fontWeight: '600'
    lineHeight: 32px
    letterSpacing: -0.01em
  headline-md:
    fontFamily: Space Grotesk
    fontSize: 20px
    fontWeight: '500'
    lineHeight: 28px
  body-lg:
    fontFamily: Manrope
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Manrope
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Manrope
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 18px
  label-lg:
    fontFamily: Manrope
    fontSize: 14px
    fontWeight: '600'
    lineHeight: 20px
    letterSpacing: 0.01em
  label-md:
    fontFamily: Manrope
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.02em
  telemetry-data:
    fontFamily: JetBrains Mono
    fontSize: 13px
    fontWeight: '500'
    lineHeight: 18px
    letterSpacing: -0.01em
  telemetry-lg:
    fontFamily: JetBrains Mono
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.02em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1rem
  gutter-mobile: 0.75rem
  margin: 1.5rem
  margin-mobile: 1rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.5rem
  space-xl: 2rem
---

## Brand & Style

This design system embodies a serene, clinical-grade digital environment designed specifically for clinical dermatology and skin tele-diagnostics. Combining high medical authority with organic tranquility, the aesthetic provides sensory rest for patients checking sensitive symptoms late at night, as well as focused visual precision for clinicians analyzing dermatological telemetry under dim lighting.

The visual direction blends **Tonal Layered Minimalism** with **Tactile Organic Elevation**. High-contrast typography guarantees uncompromising legibility for medical scores, lesion classifications, and dosage instructions. Soft, controlled radii and crisp micro-borders evoke the structured precision of medical diagnostic instrumentation, balanced by restorative botanical undertones that counteract clinical anxiety.

## Colors

The palette relies on a deeply grounded botanical-chlorophyll spectrum designed for fatigue-free viewing.

- **Background Foundations:** Primary canvas base is set to `#0c1511`, stepping up to `#121e18` for elevated page containers.
- **Surface Elevation Containers:**
  - Base Surface: `#182620`
  - High Surface (Cards, interactive sheets): `#1f3129`
  - Highest Surface (Hover states, elevated modals, dialogs): `#283e34`
- **Primary & Mint Accents:** Actionable surfaces and baseline health confirmations use primary emerald `#52b788`, secondary cool mint `#a7d7c5`, and active highlight mint `#74c69d`.
- **Telemetry & Typography:** High-contrast off-white `#f0f7f4` for titles and critical clinical values; muted sage `#c8ded5` for secondary body copy, descriptive text, and metadata.
- **Clinical Severity Spectrum:**
  - Moderate / Watchful Alert: Warm muted amber `#f4a261`
  - Acute / Elevated Severity: Coral `#e76f51`
- **Structural Outlines:** Crisp architectural hairline borders in `#253a30` maintain surface separation without relying on heavy dropshadows.

## Typography

The typographic hierarchy prioritizes instantaneous clinical comprehension under varied illumination conditions:

1. **Space Grotesk (Headlines):** Delivers clean technological authority without sterile harshness. Its geometric clarity frames clinical stages and section headers.
2. **Manrope (Body & UI Labels):** Offers geometric legibility, uniform stroke weights, and open counters, ensuring patient instructions and medical notes remain effortless to read.
3. **JetBrains Mono (Clinical Telemetry):** Reserved for quantitative metrics, SCORAD/PASI scoring, patch test indices, and timestamps. It guarantees vertical tabular alignment and diagnostic exactness.

## Layout & Spacing

The system enforces a responsive column fluid layout:
- **Mobile (<600px):** 4-column layout with `1rem` outer margins and `0.75rem` gutters. Touch targets must honor the minimum 48x48dp interactive bounding box.
- **Tablet (600px–1023px):** 8-column layout with `1.5rem` outer margins and `1rem` gutters for dual-pane diagnostics (imagery on leading edge, telemetry parameters on trailing edge).
- **Desktop/Clinical Monitor (>=1024px):** 12-column layout with max container width of `1280px` to maintain optimal line length for patient histories and dermatoscopy feeds.

Component spacing adheres strictly to an 8pt architectural rhythm, with 4pt (`space-xs`) reserved for metadata badge padding and dense tabular metrics.

## Elevation & Depth

Visual hierarchy does not use diffuse blurs or high-offset black dropshadows, which create visual murkiness on OLED panels. Instead, depth is established through **Tonal Stepping with Hairline Crisp Borders**:

1. **Level 0 (Canvas Base):** Ground color `#0c1511`. Flat.
2. **Level 1 (Card & Section Container):** Surface `#182620` bordered with 1px solid `#253a30`. No drop shadow.
3. **Level 2 (Active/Selected Card & Floating Modals):** Surface `#1f3129` with 1px solid `#2f4a3e`, supported by a directional ambient glow: `0 8px 24px -4px rgba(12, 21, 17, 0.75), 0 0 1px 1px rgba(82, 183, 136, 0.12)`.
4. **Level 3 (Diagnostic Flyouts & Critical Dialogs):** Surface `#283e34` with 1px solid `#52b788` at 30% alpha, shadowed with `0 16px 36px -6px rgba(0, 0, 0, 0.6)`.

## Shapes

The shape system balances modern clinical structure with calming organic curves. Surfaces utilize `0.5rem` (8px) for inputs and chips, scaling to `1rem` (16px) for telemetry cards and diagnostic panels. Full pills are strictly reserved for severity indicators, triage tags, and floating circular action buttons.

## Components

### Buttons
- **Primary:** Background `#52b788`, text `#0c1511` (600 weight), height 48px, roundedness 8px. Hover/Pressed: `#74c69d`.
- **Secondary / Ghost:** Transparent base, border 1px solid `#253a30`, text `#f0f7f4`. Active state transitions fill to `#1f3129`.
- **Severity Action:** Background `#e76f51` or `#f4a261`, text `#0c1511`. Used strictly for urgent triage escalations.

### Chips & Badges
- **Clinical Category Chip:** Background `#182620`, border 1px solid `#253a30`, text `#c8ded5`, rounded-full (pill). Height 32px.
- **Severity Status Badge:** Height 24px, padding 2px 8px. 
  - Mild/Controlled: `#182620` fill, `#52b788` text with leading 6px glowing indicator dot.
  - Moderate: `#182620` fill, `#f4a261` border and text.
  - Acute: `#182620` fill, `#e76f51` border and text.

### Cards & Telemetry Containers
- Background `#182620`, 1px solid border `#253a30`, padding `1.25rem`, border-radius 16px.
- Metric values within cards utilize `telemetry-lg` in `#f0f7f4`, flanked by trend deltas in `#a7d7c5` or severity accents.

### Input Fields
- Container fill `#121e18`, 1px solid `#253a30`, height 52px, corner radius 8px, text `#f0f7f4`, placeholder `#5a796c`.
- Focus state: Border transitions to `#52b788` with a subtle 2px outer aura: `0 0 0 2px rgba(82, 183, 136, 0.2)`.

### Checkboxes & Radios
- Unchecked: 20x20dp outline in `#253a30` on `#121e18`.
- Checked: `#52b788` solid fill with `#0c1511` check icon. Radio transitions use an inner `#52b788` dot with a 3px offset.

### Dermatology Image Frame
- Dedicated component for dermatoscope captures: 1px border `#2f4a3e`, nested in card `#182620` with an overlay containing JetBrains Mono timestamp and calibration scale markings in `#a7d7c5`.