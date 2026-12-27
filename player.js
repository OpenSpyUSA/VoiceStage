"use strict";
const media = {
  movie: ["The-Longest-Movie-AI-cover.mp4", "BV1D1421k7Qt"],
  humor: ["Black-Humor-AI-cover.mp4", "BV1mf4y147ad"]
};
const get = selector => document.querySelector(selector);
const tracks = [...document.querySelectorAll("nav a")];
const video = get("video");
const play = get(".play");
const share = get("#share");
const shareText = share.querySelector("span");
let track, timer;
function select(id) {
  if (!Object.hasOwn(media, id)) id = "movie";
  if (track === id) return;
  const row = tracks.find(link => link.dataset.id === id);
  const title = row.querySelector("strong").textContent;
  const [file, credit] = media[id];
  track = id;
  tracks.forEach(link => link.removeAttribute("aria-current"));
  row.setAttribute("aria-current","page");
  video.pause();
  video.controls = false;
  video.poster = "./media/" + id + ".jpg";
  video.src = "./media/" + id + ".mp4";
  video.setAttribute("aria-label", title + "，AI 翻唱");
  video.load();
  play.hidden = false;
  play.setAttribute("aria-label","播放" + title);
  get("#error").hidden = get("#url").hidden = true;
  get("h1").textContent = title;
  get("#duration").textContent = row.querySelector("small").textContent;
  get("#download").href = "https://github.com/OpenSpyUSA/VoiceStage/releases/download/v0.1.0/" + file;
  get("#credit").href = "https://www.bilibili.com/video/" + credit + "/";
  shareText.textContent = "复制链接";
  document.title = title + " · AI 翻唱 | VoiceStage 声场";
}
function fromUrl() {
  select(new URLSearchParams(location.search).get("v"));
}
function failed() {
  get("#error").hidden = false;
  play.hidden = false;
  video.controls = false;
}
play.addEventListener("click", async () => {
  const id = track;
  if (video.error) video.load();
  get("#error").hidden = true;
  play.hidden = true;
  video.controls = true;
  try {
    await video.play();
  } catch (error) {
    if (track === id && error.name !== "AbortError") failed();
  }
});
video.addEventListener("error", failed);
tracks.forEach(link => link.addEventListener("click", event => {
  if (event.metaKey || event.ctrlKey || event.altKey || event.shiftKey || event.button) return;
  event.preventDefault();
  if (track !== link.dataset.id) {
    history.pushState(null, "", link.href);
    fromUrl();
  }
  if (matchMedia("(max-width: 860px)").matches) get("header").scrollIntoView();
}));
share.hidden = false;
share.addEventListener("click", async () => {
  const url = new URL("?v=" + track, location.href).href;
  clearTimeout(timer);
  try {
    await navigator.clipboard.writeText(url);
    shareText.textContent = "已复制";
    timer = setTimeout(() => {shareText.textContent = "复制链接";}, 1800);
  } catch {
    const field = get("#url");
    field.value = url;
    field.hidden = false;
    field.select();
  }
});
window.addEventListener("popstate", fromUrl);
fromUrl();
