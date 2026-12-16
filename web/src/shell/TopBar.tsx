/* The bar on every page: Glass Box (home) · Story · Runs · Forward pass · the model. */
import type { MouseEvent, ReactNode } from "react";
import { FORWARD_PASS, href, navigate, type Route } from "../route";

/** An in-app link: a real address (open in a new tab works), without reloading the page. */
export function Link({ to, className, children, current, title }: {
  to: Route; className?: string; children: ReactNode; current?: boolean | "step"; title?: string;
}) {
  const onClick = (e: MouseEvent) => {
    if (e.metaKey || e.ctrlKey || e.shiftKey || e.button !== 0) return;
    e.preventDefault();
    navigate(to);
  };
  return <a href={href(to)} className={className} onClick={onClick} title={title}
    aria-current={current === true ? "page" : current || undefined}>{children}</a>;
}

export function TopBar({ here, model, children }: { here: "home" | "story" | "runs"; model?: string; children?: ReactNode }) {
  return (
    <header className="pad">
      <div className="wrap">
        <nav className="top" aria-label="Glass Box">
          <Link to={{ view: "home" }} className="logo" current={here === "home"}>Glass Box</Link>
          <Link to={{ view: "story" }} current={here === "story"}>Story</Link>
          <Link to={{ view: "home", anchor: "runs" }} current={here === "runs"}>Runs</Link>
          <a href={FORWARD_PASS}>Forward pass</a>
          {model && <span className="model">Model: {model}</span>}
        </nav>
        {children}
      </div>
    </header>
  );
}
