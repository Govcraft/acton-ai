# acton-ai Documentation

Documentation site for [acton-ai](https://github.com/Govcraft/acton-ai) - an agentic AI framework built on the actor model.

Built with [Tailwind CSS](https://tailwindcss.com) and [Next.js](https://nextjs.org).

## Getting started

From the `docs/` directory, install dependencies with pnpm 10 on Node.js 20.

```bash
pnpm install --frozen-lockfile
```

Start the development server.

```bash
pnpm dev
```

Open [http://localhost:3000](http://localhost:3000) in your browser.

## Building

To reproduce the GitHub Pages export in `out/`, set the project base path.

```bash
NEXT_PUBLIC_BASE_PATH=/acton-ai pnpm build
```

## Customizing

Edit files in the `/src` folder. The site will auto-update as you edit.

## Search

Global search is powered by [FlexSearch](https://github.com/nextapps-de/flexsearch) and works automatically by scanning documentation pages. Configure search in `/src/markdoc/search.mjs`.
