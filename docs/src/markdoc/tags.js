import { Callout } from '@/components/Callout'
import { QuickLink, QuickLinks } from '@/components/QuickLinks'

const tags = {
  callout: {
    attributes: {
      title: { type: String },
      type: {
        type: String,
        default: 'note',
        matches: ['note', 'warning'],
        errorLevel: 'critical',
      },
    },
    render: Callout,
  },
  figure: {
    selfClosing: true,
    attributes: {
      src: { type: String },
      alt: { type: String },
      caption: { type: String },
    },
    render: ({ src, alt = '', caption }) => (
      <figure>
        {/* eslint-disable-next-line @next/next/no-img-element */}
        <img src={src} alt={alt} />
        <figcaption>{caption}</figcaption>
      </figure>
    ),
  },
  // A picture of the terminal, in the page's own theme. `name` is the
  // file's name under /chat without `-dark.png` or `-light.png`.
  terminal: {
    selfClosing: true,
    attributes: {
      name: { type: String, required: true },
      alt: { type: String, required: true },
      caption: { type: String },
    },
    render: ({ name, alt, caption }) => {
      const base = `${process.env.NEXT_PUBLIC_BASE_PATH || ''}/chat/${name}`
      return (
        <figure>
          {/* The column is narrower than a terminal: each opens full size. */}
          <a className="dark:hidden" href={`${base}-light.png`}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`${base}-light.png`} alt={alt} />
          </a>
          <a className="hidden dark:block" href={`${base}-dark.png`}>
            {/* eslint-disable-next-line @next/next/no-img-element */}
            <img src={`${base}-dark.png`} alt={alt} />
          </a>
          {caption && <figcaption>{caption}</figcaption>}
        </figure>
      )
    },
  },
  'quick-links': {
    render: QuickLinks,
  },
  'quick-link': {
    selfClosing: true,
    render: QuickLink,
    attributes: {
      title: { type: String },
      description: { type: String },
      icon: { type: String },
      href: { type: String },
    },
  },
}

export default tags
