/* Addresses. One page, three views, chosen by the query string so GitHub Pages needs no server routes:
 *   /                                  home
 *   /?view=story#<step>                the story        (old links: /#<step>)
 *   /?view=run&trace=<file>&event=<id> a run            (old links: ?view=explore)
 * The forward pass is a separate app at /forward-pass/. */
import { useEffect, useState } from "react";
import { STEP_IDS } from "./story/chapters";

export const BASE = import.meta.env.BASE_URL;
export const FORWARD_PASS = `${BASE}forward-pass/`;
export const DEFAULT_TRACE = "accra-umbrella.json";

export type Route =
  | { view: "home"; anchor?: string }
  | { view: "story"; step?: string }
  | { view: "run"; trace: string; event?: string; tab?: string; compare?: string };

export function parse(search: string, hash: string): Route {
  const q = new URLSearchParams(search);
  const view = q.get("view");
  const id = hash.replace(/^#/, "");
  if (view === "run" || view === "explore")
    return { view: "run", trace: q.get("trace") ?? DEFAULT_TRACE, event: q.get("event") ?? undefined,
      tab: q.get("tab") ?? undefined, compare: q.get("compare") ?? undefined };
  if (view === "story" || (!view && STEP_IDS.includes(id))) return { view: "story", step: id || undefined };
  return { view: "home", anchor: id || undefined };
}

export function href(r: Route): string {
  if (r.view === "home") return BASE + (r.anchor ? `#${r.anchor}` : "");
  if (r.view === "story") return `${BASE}?view=story${r.step ? `#${r.step}` : ""}`;
  const q = new URLSearchParams({ view: "run", trace: r.trace });
  if (r.event) q.set("event", r.event);
  if (r.tab) q.set("tab", r.tab);
  if (r.compare) q.set("compare", r.compare);
  return `${BASE}?${q}`;
}

const CHANGED = "glassbox:route";

export function navigate(r: Route, replace = false): void {
  const url = href(r);
  if (replace) history.replaceState(null, "", url);
  else history.pushState(null, "", url);
  dispatchEvent(new Event(CHANGED));
  if (!replace && r.view !== "run") scrollTo(0, 0);
}

export function useRoute(): Route {
  const read = () => parse(location.search, location.hash);
  const [route, setRoute] = useState(read);
  useEffect(() => {
    const on = () => setRoute(read());
    for (const e of ["popstate", "hashchange", CHANGED]) addEventListener(e, on);
    return () => { for (const e of ["popstate", "hashchange", CHANGED]) removeEventListener(e, on); };
  }, []);
  return route;
}
