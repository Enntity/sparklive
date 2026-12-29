// SPDX-License-Identifier: Apache-2.0

export interface SparkLiveOptions {
  url?: string;
  entity?: string;
  mic?: boolean;
  camera?: boolean;
  autoGainControl?: boolean;
  /** What the entity shows beside its picture. Without one it is told that nobody can see it. */
  canvas?: import("./canvas.js").EntityCanvas | null;
}

export interface DirectOptions {
  mood?: string;
  gesture?: string;
}

export interface SpeakOptions {
  entity?: string;
  mood?: string;
  voiceRegister?: "warm" | "curious" | "playful" | "excited" | "soft" | "thoughtful" | "";
}

export class SparkLiveClient extends EventTarget {
  url: string;
  entity: string;
  micEnabled: boolean;
  cameraEnabled: boolean;
  connected: boolean;

  constructor(options?: SparkLiveOptions);
  health(): Promise<Record<string, unknown>>;
  connect(videoEl?: HTMLVideoElement | null, opts?: { mic?: boolean; camera?: boolean }): Promise<void>;
  disconnect(): Promise<void>;
  startCamera(opts?: { intervalMs?: number; width?: number; height?: number }): Promise<void>;
  stopCamera(): Promise<void>;
  sendText(text: string, opts?: { attachCamera?: boolean }): void;
  dream(show: "me" | "scene" | "home", text?: string): void;
  speak(text: string, opts?: SpeakOptions): Promise<Record<string, unknown>>;
  direct(opts?: DirectOptions): Promise<Record<string, unknown>>;
  bargeIn(): Promise<Record<string, unknown>>;
  switchEntity(entity: string, opts?: { mood?: string }): Promise<Record<string, unknown>>;
  setBridgeConfig(patch: Record<string, unknown>): Promise<Record<string, unknown>>;
}

export class SparkLiveElement extends HTMLElement {
  video: HTMLVideoElement;
  client: SparkLiveClient | null;
  connect(opts?: { mic?: boolean; camera?: boolean }): Promise<void>;
  disconnect(): Promise<void>;
  sendText(text: string, opts?: { attachCamera?: boolean }): void;
  speak(text: string, opts?: SpeakOptions): Promise<Record<string, unknown>> | undefined;
  direct(opts?: DirectOptions): Promise<Record<string, unknown>> | undefined;
  bargeIn(): Promise<Record<string, unknown>> | undefined;
}

export function callReview(now?: () => number): {
  observe(event: {type: string; [key: string]: unknown}): void;
  finish(discard?: boolean): {name: string; content: string} | undefined;
};
