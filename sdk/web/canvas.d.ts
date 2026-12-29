// SPDX-License-Identifier: Apache-2.0
/** docs/CANVAS.md is the standard. */
export interface CanvasItem {
  id: string;
  kind: "markdown" | "html" | "text" | "image" | "video" | "pdf" | "link";
  title?: string;
  text?: string;
  url?: string;
  data?: string;
  mime?: string;
  links?: { title: string; url: string }[];
  seconds?: number;
}
export type CanvasCommand =
  | { op: "hide"; id?: string }
  | ({ op: "show"; id: string; place?: "beside" | "full"; append?: boolean } & Partial<CanvasItem>);
export interface CanvasState { items: Map<string, CanvasItem>; place: "beside" | "full" }

export class EntityCanvas {
  state: CanvasState;
  onstate: (state: { id: string; state: "shown" | "failed" | "closed"; reason?: string }) => void;
  constructor(root: HTMLElement, options?: { onplace?: (place: "beside" | "full" | "") => void });
  take(command: CanvasCommand): void;
  clear(): void;
}
export function nothing(): CanvasState;
export function apply(state: CanvasState, command: CanvasCommand): CanvasState;
export function markdown(text: string): unknown[];
export function address(url: string): string;
export function sealed(html: string, look?: string): string;
