// Makes the name in the header a link to the home page, the same address as the hidden logo link.
document$.subscribe(() => {
  const name = document.querySelector('.md-header__topic:first-child .md-ellipsis');
  const home = document.querySelector('.md-header .md-logo');
  if (!name || !home || name.querySelector('a')) return;
  const link = document.createElement('a');
  link.href = home.href;
  link.textContent = name.textContent.trim();
  name.replaceChildren(link);
});
