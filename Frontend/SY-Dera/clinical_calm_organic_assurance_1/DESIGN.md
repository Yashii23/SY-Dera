---
name: Clinical Calm & Organic Assurance
colors:
  surface: '#f1fcf7'
  surface-dim: '#d1ddd8'
  surface-bright: '#f1fcf7'
  surface-container-lowest: '#ffffff'
  surface-container-low: '#ebf6f1'
  surface-container: '#e5f0eb'
  surface-container-high: '#dfebe6'
  surface-container-highest: '#dae5e0'
  on-surface: '#141e1b'
  on-surface-variant: '#414843'
  inverse-surface: '#28332f'
  inverse-on-surface: '#e8f3ee'
  outline: '#717973'
  outline-variant: '#c1c8c1'
  surface-tint: '#406652'
  primary: '#0b3322'
  on-primary: '#ffffff'
  primary-container: '#244a37'
  on-primary-container: '#90b9a0'
  inverse-primary: '#a6d0b7'
  secondary: '#356758'
  on-secondary: '#ffffff'
  secondary-container: '#b8eeda'
  on-secondary-container: '#3b6e5e'
  tertiary: '#492202'
  on-tertiary: '#ffffff'
  tertiary-container: '#643815'
  on-tertiary-container: '#e1a277'
  error: '#ba1a1a'
  on-error: '#ffffff'
  error-container: '#ffdad6'
  on-error-container: '#93000a'
  primary-fixed: '#c2ecd2'
  primary-fixed-dim: '#a6d0b7'
  on-primary-fixed: '#002113'
  on-primary-fixed-variant: '#284e3b'
  secondary-fixed: '#b8eeda'
  secondary-fixed-dim: '#9cd1be'
  on-secondary-fixed: '#002018'
  on-secondary-fixed-variant: '#1b4f41'
  tertiary-fixed: '#ffdcc6'
  tertiary-fixed-dim: '#fbb88b'
  on-tertiary-fixed: '#301400'
  on-tertiary-fixed-variant: '#693c19'
  background: '#f1fcf7'
  on-background: '#141e1b'
  surface-variant: '#dae5e0'
typography:
  display-lg:
    fontFamily: Plus Jakarta Sans
    fontSize: 32px
    fontWeight: '700'
    lineHeight: 40px
    letterSpacing: -0.02em
  headline-lg:
    fontFamily: Plus Jakarta Sans
    fontSize: 26px
    fontWeight: '700'
    lineHeight: 34px
    letterSpacing: -0.015em
  headline-md:
    fontFamily: Plus Jakarta Sans
    fontSize: 22px
    fontWeight: '600'
    lineHeight: 28px
    letterSpacing: -0.01em
  headline-sm:
    fontFamily: Plus Jakarta Sans
    fontSize: 18px
    fontWeight: '600'
    lineHeight: 24px
  body-lg:
    fontFamily: Plus Jakarta Sans
    fontSize: 16px
    fontWeight: '400'
    lineHeight: 24px
  body-md:
    fontFamily: Plus Jakarta Sans
    fontSize: 14px
    fontWeight: '400'
    lineHeight: 20px
  body-sm:
    fontFamily: Plus Jakarta Sans
    fontSize: 12px
    fontWeight: '400'
    lineHeight: 18px
  label-lg:
    fontFamily: Plus Jakarta Sans
    fontSize: 14px
    fontWeight: '600'
    lineHeight: 20px
    letterSpacing: 0.01em
  label-md:
    fontFamily: Plus Jakarta Sans
    fontSize: 12px
    fontWeight: '600'
    lineHeight: 16px
    letterSpacing: 0.02em
  label-sm:
    fontFamily: Plus Jakarta Sans
    fontSize: 11px
    fontWeight: '600'
    lineHeight: 14px
    letterSpacing: 0.04em
rounded:
  sm: 0.25rem
  DEFAULT: 0.5rem
  md: 0.75rem
  lg: 1rem
  xl: 1.5rem
  full: 9999px
spacing:
  gutter: 1rem
  margin: 1.25rem
  space-xs: 0.25rem
  space-sm: 0.5rem
  space-md: 1rem
  space-lg: 1.25rem
  space-xl: 1.5rem
---

## Brand & Style

This design system delivers a clinical yet deeply empathetic aesthetic tailored for chronic dermatological care. The emotional baseline is intentional relief, scientific precision, and domestic calm. It strips away cold, intimidating laboratory tropes while avoiding the gimmicky trends of consumer fitness or generative AI sci-fi tools. 

Key attributes:
- **Clinical Competence:** Visual rhythm and typography signal medical-grade reliability and diagnostic clarity without inducing clinical anxiety.
- **Organic Serenity:** A warm, nature-derived palette communicates soothing skin health, healing, and biological balance.
- **Frictionless Utility:** High scannability, prominent reassurance states, and deterministic touch responses optimize interactions for users who may be experiencing active physical discomfort.

The overall style leans toward **Warm Modern Minimalist Healthcare**: expansive white space, soft botanical tints, grounded tonal elevations, and gentle geometry engineered specifically for native Flutter widgets.

## Colors

The color system centers around restorative, low-arousal tones designed to visually soothe users managing inflamed or distressed skin.

### Palette Roles
- **Primary (`#244A37`):** Deep Forest Sage. Imparts authority, grounding, and focused clinical clarity. Applied to primary CTAs, active navigation items, and prominent diagnostic headlines.
- **Secondary (`#5B8E7D`):** Balanced Meadow Sage. Used for secondary actions, active chip highlights, structural dividers, and supportive category tags.
- **Tertiary / Accent (`#E8A87C`):** Warm Peach Ochre. Used strictly for intentional callouts, non-critical highlights, onboarding focal points, and calming reminders.
- **Neutral Primary (`#1A2421`):** Deep Slate Ink. The primary reading color, offering WCAG AAA contrast against light surfaces without the stark harshness of pure black.
- **Neutral Secondary (`#4A5550`):** Muted Slate. Used for supporting body text, form field labels, and secondary metadata.
- **Neutral Tertiary (`#8A9690`):** Soft Ash Green. Reserved for inactive icons, disabled states, and subtle border strokes.
- **Canvas / Background (`#F9FAF8`):** Off-White Alabaster with a subtle warm sage undertone.
- **Surface (`#FFFFFF`):** Pure white for elevated cards and modal sheets, providing crisp internal contrast against the background.

### Severity Diagnostic Tokens
Diagnostic scoring requires an unambiguous, non-alarmist semantic spectrum:
- **Mild (`#4A8B6F`):** Gentle Olive Sage. Denotes low inflammation and controlled states.
- **Moderate (`#D9822B`):** Warm Ochre Amber. Signals caution, flare monitoring, and recommended treatment application.
- **Severe (`#C85A54`):** Muted Terracotta Coral. Communicates acute flare-ups and physician escalation needs without the jarring, panic-inducing tone of raw digital red.

## Typography

The type system is powered by **Plus Jakarta Sans**, offering geometric warmth balanced with humanistic, legible contours. The open counters and clean apertures remain sharp and comfortable across Android screens of varying pixel densities.

### Rules of Usage
- **Diagnostic Numbers & Percentages:** For AI confidence ratings or tracking metrics, render numbers using `headline-lg` or `display-lg` with a font weight of `700` and pair them with `label-md` uppercase descriptors to avoid ambiguity.
- **Readability & Paragraphs:** Medical assessments, guidance notes, and medication regimens must use `body-md` or `body-lg` with loose line-heights (`1.5x` minimum) to prevent visual fatigue.
- **Button Labels:** Always apply `label-lg` with strict sentence case (e.g., "Start skin scan", not "START SKIN SCAN") to preserve an unhurried, reassuring demeanor.

## Layout & Spacing

The layout is built for native mobile ergonomics, specifically targeted at Android viewports (360dp to 412dp screen widths). 

### Layout Rhythm
- **Outer Margins:** Fixed at `1.25rem` (20dp) to create a relaxed, airy boundary away from hardware bezels and system bars. On narrower displays (≤360dp), drop to `1rem` (16dp).
- **Column Grid:** 4-column fluid mobile grid with `1rem` (16dp) gutters.
- **Touch Ergonomics:** Interactive elements adhere strictly to a `48x48dp` minimum bounding box to support single-hand, stress-free touch interactions.
- **Vertical Stacking:** Vertical gaps between decoupled card modules use `1.25rem` (20dp). Internal container padding defaults to `1rem` (16dp) or `1.25rem` (20dp).

## Elevation & Depth

Visual hierarchy relies on quiet tonal elevation and organic, diffused ambient drop shadows rather than stacked lines or hard drops. This approach avoids clinical severity and maintains a tranquil digital presence.

### Depth Hierarchy
- **Level 0 (Flat / Canvas):** Neutral background (`#F9FAF8`). All persistent base content resides here.
- **Level 1 (Card & Content Blocks):** Solid pure white surfaces (`#FFFFFF`) elevated by a tinted ambient shadow: `0px 4px 20px -2px rgba(44, 94, 67, 0.06)`. A soft, low-contrast border (`1px solid #E3EFE9`) may be added to maintain structural edge definition against varying mobile displays.
- **Level 2 (Active Cards & Floating Menus):** Applied to active scan panels, popovers, and sticky control bars: `0px 8px 24px -4px rgba(44, 94, 67, 0.10)`.
- **Level 3 (Modals & Bottom Sheets):** Full modal bottom sheets and emergency clinical prompts: `0px -8px 32px 0px rgba(26, 36, 33, 0.12)`.
- **Strict Exclusions:** No multi-color glow effects, no skeuomorphic glass blurring, and no neon specular highlights.

## Shapes

The shape vocabulary uses soft, welcoming corners to evoke skin gentleness, safety, and modern organic ergonomics.

### Implementation Guidelines
- **Main Cards & Panels:** Styled with an outer corner radius of `20px` to `24px` (`rounded-xl`), creating a warm, non-threatening container for scan results and daily tracking cards.
- **Interactive Buttons:** Primary and secondary action buttons feature a `14px` to `16px` corner radius (`rounded-lg`), providing solid visual grounding while remaining friendly to the thumb.
- **Badges & Chips:** Severity indicators, condition tags, and navigation filters strictly use pill curvature (`999px`), distinguishing informational metadata from actionable rectangular cards.
- **Form Inputs:** Input surfaces and search bars use a `12px` to `14px` border radius, ensuring visual cohesion with nearby action buttons.

## Components

Components are mapped directly to native Flutter widgets to maintain high engineering fidelity.

### Buttons (`FilledButton`, `OutlinedButton`, `TextButton`)
- **Primary (`FilledButton`):** Background `#244A37`, text and icon `#FFFFFF`. Height: 52dp. Corner radius: 14dp. Focus and press states trigger a subtle color blend to `#1A2421`.
- **Secondary (`OutlinedButton`):** Surface transparent, border `1.5px solid #5B8E7D`, text `#244A37`. Height: 52dp. Corner radius: 14dp.
- **Text Button (`TextButton`):** Padding 8dp 16dp, text `#244A37`, weight 600. No border or background fill.

### Severity Badge & Chips (`Chip`)
- **Pill Badges (`999px` radius):**
  - *Mild:* Background `#E3EFE9`, text `#244A37`, border `1px solid #4A8B6F` (opacity 30%).
  - *Moderate:* Background `#FDF3E7`, text `#A45811`, border `1px solid #D9822B` (opacity 30%).
  - *Severe:* Background `#FBEAE9`, text `#9B332E`, border `1px solid #C85A54` (opacity 30%).
- **Interactive Filter Chips:** Unselected state `#FFFFFF` with `1px solid #E3EFE9`; selected state `#244A37` with pure white text. Height: 36dp.

### Cards (`Card`)
- Flat white fill (`#FFFFFF`), margin vertical 8dp, border radius 20dp, padding 16dp to 20dp.
- Subtle edge stroke: `1px solid #E3EFE9`. Shadow: `0 4px 20px -2px rgba(44, 94, 67, 0.06)`. Never use harsh border dividers inside cards; use whitespace and `body-sm` neutral typography for separation.

### Input Fields (`TextField` / `TextFormField`)
- **Container:** Background `#FFFFFF`, height 56dp, corner radius 14dp, border `1.5px solid #E3EFE9`.
- **Active Focus:** Border transitions to `#244A37` at 2px thickness. No exterior halo glow.
- **Placeholder Text:** Neutral secondary color `#8A9690`, font size 14px.

### Checkboxes & Radios (`Checkbox`, `Radio`)
- Rounded square (4dp corner radius) for checkboxes; circular for radios.
- Inactive: Border `2px solid #8A9690`.
- Active: Fill `#244A37` with crisp white inner check/dot. Touch hit-box padded out to 48dp x 48dp.

### Domain-Specific Components
- **Skin Scan Viewport (Camera Guidance Frame):** Rounded rectangular viewfinder with an overlaid continuous curve (`24px` radius). Bounding brackets use `#FFFFFF` at 80% opacity with instructional pills floating overhead on a `#1A2421` semi-transparent backing.
- **Flare Timeline / Trend Chart:** Minimalist sparklines and line nodes tinted with `#5B8E7D` over `#F9FAF8` backgrounds, using mild/moderate/severe dot markers to visually track eczema flare fluctuations over time.