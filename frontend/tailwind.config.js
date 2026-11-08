/** @type {import('tailwindcss').Config} */
export default {
  content: ['./index.html', './src/**/*.{js,ts,jsx,tsx}'],
  theme: {
    extend: {
      colors: { ink: '#07111f', panel: '#0c1929', line: '#1d3146', teal: '#31d6c0', electric: '#5b9dff' },
      boxShadow: { glow: '0 0 36px rgba(49, 214, 192, 0.08)' },
    },
  },
  plugins: [],
}
