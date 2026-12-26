/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  darkMode: 'class',
  theme: {
    extend: {
      colors: {
        obsidian: '#09090B',
        midnight: '#0B1120',
        slateGlass: 'rgba(15, 23, 42, 0.72)',
        accentBlue: '#3B82F6',
        accentCyan: '#06B6D4',
        accentViolet: '#8B5CF6',
      },
      fontFamily: {
        sans: ['Inter', 'system-ui', '-apple-system', 'sans-serif'],
        mono: ['JetBrains Mono', 'ui-monospace', 'monospace'],
      },
      boxShadow: {
        glass: '0 8px 32px rgba(0, 0, 0, 0.45)',
        glowBlue: '0 0 28px rgba(59, 130, 246, 0.18)',
        glowCyan: '0 0 28px rgba(6, 182, 212, 0.18)',
      },
    },
  },
  plugins: [],
};
