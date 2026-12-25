import { Fragment } from 'react'
import clsx from 'clsx'
import { Highlight } from 'prism-react-renderer'

import { Button } from '@/components/Button'

const codeLanguage = 'toml'
const code = `default_provider = "ollama"

[providers.ollama]
type = "ollama"
model = "qwen2.5:7b"
top_k = 40`

const tabs = [
  { name: 'acton-ai.toml', isActive: true },
  { name: 'Cargo.toml', isActive: false },
]

export function Hero() {
  return (
    <div className="overflow-hidden bg-slate-900 dark:-mt-19 dark:-mb-32 dark:pt-19 dark:pb-32">
      <div className="py-16 sm:px-2 lg:px-0 lg:py-20">
        <div className="mx-auto grid max-w-2xl grid-cols-1 items-center gap-x-8 gap-y-16 px-4 lg:max-w-8xl lg:grid-cols-2 lg:px-8 xl:gap-x-16 xl:px-12">
          <div className="md:text-center lg:text-left">
            <p className="font-display text-5xl font-semibold tracking-tight text-balance text-white">
              Agentic AI on the actor model.
            </p>
            <p className="mt-3 text-2xl tracking-tight text-slate-400">
              Build intelligent AI agents with message-passing actors. Async,
              resilient, and composable.
            </p>
            <div className="mt-8 flex gap-4 md:justify-center lg:justify-start">
              <Button href="/docs/installation">Get started</Button>
              <Button
                href="https://github.com/Govcraft/acton-ai"
                variant="secondary"
              >
                View on GitHub
              </Button>
            </div>
          </div>
          <div className="xl:pl-10">
            <div className="rounded-[3px] border border-slate-700 bg-slate-950">
              <div className="flex border-b border-slate-700 font-mono text-xs">
                {tabs.map((tab) => (
                  <div
                    key={tab.name}
                    className={clsx(
                      '-mb-px border-b px-4 py-2.5',
                      tab.isActive
                        ? 'border-brand-400 text-slate-50'
                        : 'border-transparent text-slate-400',
                    )}
                  >
                    {tab.name}
                  </div>
                ))}
              </div>
              <div className="flex items-start px-4 pt-5 text-sm">
                <div
                  aria-hidden="true"
                  className="border-r border-slate-700 pr-4 font-mono text-slate-500 select-none"
                >
                  {Array.from({
                    length: code.split('\n').length,
                  }).map((_, index) => (
                    <Fragment key={index}>
                      {(index + 1).toString().padStart(2, '0')}
                      <br />
                    </Fragment>
                  ))}
                </div>
                <Highlight
                  code={code}
                  language={codeLanguage}
                  theme={{ plain: {}, styles: [] }}
                >
                  {({
                    className,
                    style,
                    tokens,
                    getLineProps,
                    getTokenProps,
                  }) => (
                    <pre
                      className={clsx(className, 'flex overflow-x-auto pb-6')}
                      style={style}
                    >
                      <code className="px-4">
                        {tokens.map((line, lineIndex) => (
                          <div key={lineIndex} {...getLineProps({ line })}>
                            {line.map((token, tokenIndex) => (
                              <span
                                key={tokenIndex}
                                {...getTokenProps({ token })}
                              />
                            ))}
                          </div>
                        ))}
                      </code>
                    </pre>
                  )}
                </Highlight>
              </div>
            </div>
          </div>
        </div>
      </div>
    </div>
  )
}
