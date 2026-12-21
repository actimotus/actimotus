// Draws each .plot with Vega, so that hovering shows the values, in the light or the dark theme.

// The activity colours that are too dark on a dark page, and what replaces them there
const DARK_COLORS = {
  '#1D3E98': '#3F62D0', // sitting
  '#572C12': '#9A5428', // squatting
  '#146817': '#2B8F31', // fast walking
  '#B63039': '#D9434D', // running
  '#8F4EAC': '#A968C6', // rowing
};

const style = dark => {
  const text = dark ? '#e2e4e9' : '#1f2328';
  const line = dark ? '#5b6069' : '#8c929c';
  return {
    font: 'Roboto',
    background: 'transparent',
    title: { color: text },
    axis: { labelColor: text, titleColor: text, domainColor: line, tickColor: line, gridColor: dark ? '#33373e' : '#dddddd' },
    legend: { labelColor: text, titleColor: text },
    view: { stroke: line },
  };
};

const draw = async () => {
  const dark = document.body.dataset.mdColorScheme === 'slate';
  for (const element of document.querySelectorAll('.plot[data-spec]')) {
    element.source ??= fetch(element.dataset.spec).then(response => response.text());
    const spec = JSON.parse(await element.source);
    const scale = spec.encoding.color.scale;
    if (dark) scale.range = scale.range.map(color => DARK_COLORS[color] ?? color);
    await vegaEmbed(element, spec, { actions: false, renderer: 'svg', config: style(dark), tooltip: { theme: dark ? 'dark' : 'light' } });
  }
};

// document$ sends a signal each time a page opens; the observer sees when the reader changes the theme
document$.subscribe(draw);
new MutationObserver(draw).observe(document.body, { attributeFilter: ['data-md-color-scheme'] });
