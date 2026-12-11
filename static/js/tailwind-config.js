globalThis.tailwind = globalThis.tailwind || {};
globalThis.tailwind.config = {
  theme: {
    extend: {
      colors: {
        'ink':            '#171C20',
        'ink-soft':       '#3E484F',
        'ink-faint':      '#6E7980',
        'accent':         '#00668A',
        'accent-soft':    '#C4E7FF',
        'panel':          '#FAF8F5',
        'thread':         '#FFFFFF',
        'hairline':       '#E3E1DC',
        'hairline-strong':'#CFCBC3',
        'warn':           '#BA1A1A',
      },
      borderRadius: {
        'card':  '10px',
        'field': '6px',
        'pill':  '9999px',
        'none':  '0',
      },
      boxShadow: {
        'elevation': '0 1px 2px rgba(23,28,32,0.06)',
      },
      fontFamily: {
        'sans': ['"Instrument Sans"', 'system-ui', 'sans-serif'],
        'mono': ['"Red Hat Mono"', 'ui-monospace', 'monospace'],
      },
      fontSize: {
        'num-xl': ['44px', { lineHeight: '1.05', letterSpacing: '-1px',  fontWeight: '600' }],
        'num-lg': ['28px', { lineHeight: '1.1',  letterSpacing: '-0.5px', fontWeight: '600' }],
        'num-md': ['18px', { lineHeight: '1.3',  fontWeight: '600' }],
        'num-sm': ['13px', { lineHeight: '1.4',  fontWeight: '500' }],
      },
    },
  },
};
if (typeof module !== 'undefined') module.exports = globalThis.tailwind.config;
