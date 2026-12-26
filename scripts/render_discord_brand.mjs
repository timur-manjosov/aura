// Rebuild the Discord uploads offline with the web lockfile's copy of sharp.
// Run from any directory after installing web/frontend's dependencies.
import { copyFile, mkdir, readFile, writeFile } from "node:fs/promises";
import { createRequire } from "node:module";
import { fileURLToPath } from "node:url";

const sharp = createRequire(new URL("../web/frontend/package.json", import.meta.url))("sharp");
const brand = new URL("../docs/brand/", import.meta.url);
const assets = new URL("../assets/discord/", import.meta.url);
const manifestFile = new URL("manifest.json", brand);
const width = 1360;
const height = 480;
const carbon = "#080F10";
const pine = "#193434";
const mint = "#51EFBA";
const porcelain = "#F1F7F5";
const slope = Math.tan(Math.PI / 8);

// Place each complete master in a nested SVG. No path surgery, masks or fonts.
async function master(name, x, y, w, h) {
  const svg = await readFile(new URL(`lyvure/${name}.svg`, brand), "utf8");
  return svg.replace("<svg ", `<svg x="${x}" y="${y}" width="${w}" height="${h}" `);
}

async function signature(mode) {
  const h = 568 * 163 / 816;
  return (await master(`monogram-${mode}`, 320, 120, 224, 224)) +
    (await master(`wordmark-${mode}`, 568, 184, 568, h));
}

function path(d, fill, stroke = "none") {
  return `<path d="${d}" fill="${fill}" stroke="${stroke}"/>`;
}

// Parallel cuts at the edges leave the lower left clear for the profile mask.
function edge(ink, accent) {
  const cut = (y) => y / slope;
  return path(`M0 0 H${cut(152)} L0 152Z`, ink) +
    path(`M0 176 L${cut(176)} 0 h${cut(8)} L0 184Z`, accent) +
    path(`M0 208 L${cut(208)} 0`, "none", ink);
}

function corners(ink, accent) {
  return edge(ink, accent) +
    `<g transform="translate(1360 480) rotate(180)">${edge(ink, accent)}</g>`;
}

function registration(ink) {
  let marks = "";
  for (const x of [72, 136, 1224, 1288]) {
    for (const y of x < width / 2 ? [368, 432] : [48, 112]) {
      marks += `M${x - 6} ${y + 0.5}h13 M${x + 0.5} ${y - 6}v13 `;
    }
  }
  return path(marks, "none", ink);
}

// Stacked knowledge layers. Both edges of each plane follow the cut angle.
function layers() {
  const span = 192;
  const rise = span * slope;
  let planes = "";
  for (const y of [352, 296, 240, 184, 128]) {
    const outline = `M0 ${y}l${span} ${-rise} ${span} ${rise} -${span} ${rise}Z`;
    planes += path(outline, y === 128 ? mint : carbon, y === 128 ? "none" : mint);
  }
  return path("M0.5 64V416 M384.5 64V416 M192.5 0V480 M-24 128.5H448 M-24 352.5H448", "none", carbon) + planes;
}

await mkdir(assets, { recursive: true });
const entries = [];
async function exportImage(nr, file, usage, alt_en, note, artwork) {
  const target = new URL(file, assets);
  if (artwork) {
    const svg = `<svg xmlns="http://www.w3.org/2000/svg" width="${width}" height="${height}">${artwork}</svg>`;
    await sharp(Buffer.from(svg)).removeAlpha().png({ compressionLevel: 9 }).toFile(fileURLToPath(target));
  } else {
    await copyFile(new URL("png/lyvure-dark-1024.png", brand), target);
  }
  const bytes = await readFile(target);
  const info = await sharp(bytes).metadata();
  entries.push({
    nr, file: "discord/" + file, width: info.width, height: info.height,
    size_kb: Math.round(bytes.length / 1024), usage, alt_en, note,
  });
}

const surface = (colour) => path("M0 0H1360V480H0Z", colour);
await exportImage("Profil", "lyvure-avatar-1024.png", "Discord profile",
  "Lyvure cut Y with a mint wedge on Carbon Black",
  "Use the full square. Discord applies the circular mask.");
await exportImage("1", "lyvure-cut-1360x480.png", "Primary Discord banner",
  "Lyvure signature between diagonal mint cuts on Carbon Black",
  "Space for the avatar at the lower left.",
  surface(carbon) + corners(pine, mint) + registration(mint) + await signature("dark"));
await exportImage("2", "lyvure-porcelain-1360x480.png", "Alternative Discord banner",
  "Lyvure signature framed by Deep Pine cuts on Porcelain",
  "Light signature with the original Pine wedge.",
  surface(porcelain) + corners(pine, carbon) + registration(pine) + await signature("light"));
await exportImage("3", "lyvure-layers-1360x480.png", "Alternative Discord banner",
  "Lyvure wordmark and stacked mint-edged planes on Deep Pine",
  "Illustration with the same 22.5 degree cut as the Y.",
  surface(pine) + await master("wordmark-dark", 264, 184, 568, 568 * 163 / 816) +
  `<g transform="translate(912 0)">${layers()}</g>`);

const manifest = JSON.parse(await readFile(manifestFile, "utf8"));
const web = manifest.filter(({ file }) => !file.startsWith("discord/"));
await writeFile(manifestFile, JSON.stringify([...entries, ...web], null, 2) + "\n");
