// Static script text only. CSS derives color-scheme from the same root attribute.
// Keep the mutable browser chrome meta outside React's managed metadata.
const BOOTSTRAP = `(() => {
  let dark = false;
  try { dark = localStorage.getItem("lyvure.theme") === "dark"; } catch {}
  document.documentElement.dataset.theme = dark ? "dark" : "light";
  const meta = document.createElement("meta");
  meta.name = "theme-color";
  meta.content = dark ? "#080F10" : "#F1F7F5";
  document.head.appendChild(meta);
})();`;

export function ThemeHead() {
  return (
    <head>
      <script>{BOOTSTRAP}</script>
    </head>
  );
}
