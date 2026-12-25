// The Acton AI brand: ACTON AI in the block letters of the terminal banner,
// drawn as squares. Colors and rules are in brand/README.md.
const VIOLET = '#875FFF'

/** The app icon: the wordmark's letter A, white on a violet tile. */
export function Logomark(props: React.ComponentPropsWithoutRef<'svg'>) {
  return (
    <svg aria-hidden="true" viewBox="0 0 64 64" fill="none" {...props}>
      <rect width="64" height="64" rx="9" fill={VIOLET} />
      <g fill="#FFFFFF" shapeRendering="crispEdges">
        <rect x="27" y="12" width="20" height="10" />
        <rect x="17" y="22" width="10" height="10" />
        <rect x="37" y="22" width="10" height="10" />
        <rect x="17" y="32" width="30" height="10" />
        <rect x="17" y="42" width="10" height="10" />
        <rect x="37" y="42" width="10" height="10" />
      </g>
    </svg>
  )
}

/**
 * The wordmark. ACTON is violet; AI takes the fill of the element, so it
 * follows the text color of the theme.
 */
export function Logo(props: React.ComponentPropsWithoutRef<'svg'>) {
  return (
    <svg
      role="img"
      aria-label="Acton AI"
      viewBox="0 0 27 4"
      shapeRendering="crispEdges"
      {...props}
    >
      <g fill={VIOLET}>
        <rect x="1" y="0" width="2" height="1" />
        <rect x="4" y="0" width="3" height="1" />
        <rect x="8" y="0" width="3" height="1" />
        <rect x="12" y="0" width="3" height="1" />
        <rect x="16" y="0" width="1" height="1" />
        <rect x="19" y="0" width="1" height="1" />
        <rect x="0" y="1" width="1" height="1" />
        <rect x="2" y="1" width="1" height="1" />
        <rect x="4" y="1" width="1" height="1" />
        <rect x="9" y="1" width="1" height="1" />
        <rect x="12" y="1" width="1" height="1" />
        <rect x="14" y="1" width="1" height="1" />
        <rect x="16" y="1" width="2" height="1" />
        <rect x="19" y="1" width="1" height="1" />
        <rect x="0" y="2" width="3" height="1" />
        <rect x="4" y="2" width="1" height="1" />
        <rect x="9" y="2" width="1" height="1" />
        <rect x="12" y="2" width="1" height="1" />
        <rect x="14" y="2" width="1" height="1" />
        <rect x="16" y="2" width="1" height="1" />
        <rect x="18" y="2" width="2" height="1" />
        <rect x="0" y="3" width="1" height="1" />
        <rect x="2" y="3" width="1" height="1" />
        <rect x="4" y="3" width="3" height="1" />
        <rect x="9" y="3" width="1" height="1" />
        <rect x="12" y="3" width="3" height="1" />
        <rect x="16" y="3" width="1" height="1" />
        <rect x="19" y="3" width="1" height="1" />
      </g>
      <g>
        <rect x="23" y="0" width="2" height="1" />
        <rect x="26" y="0" width="1" height="1" />
        <rect x="22" y="1" width="1" height="1" />
        <rect x="24" y="1" width="1" height="1" />
        <rect x="26" y="1" width="1" height="1" />
        <rect x="22" y="2" width="3" height="1" />
        <rect x="26" y="2" width="1" height="1" />
        <rect x="22" y="3" width="1" height="1" />
        <rect x="24" y="3" width="1" height="1" />
        <rect x="26" y="3" width="1" height="1" />
      </g>
    </svg>
  )
}
