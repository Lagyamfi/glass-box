import { createContext, useContext } from "react";

/** Simple view for everyone; Under the hood shows raw prompts, token ids and API payloads. */
export const ModeContext = createContext<{ hood: boolean }>({ hood: false });
export const useMode = () => useContext(ModeContext);
