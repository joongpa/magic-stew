import { frameKey, type Clip, type Frame } from "./labels";

const dbName = "cube-pose-labeler";
let opening: Promise<IDBDatabase> | undefined;

function database() {
  opening ??= new Promise<IDBDatabase>((resolve, reject) => {
    const request = indexedDB.open(dbName, 1);
    request.onupgradeneeded = () => {
      request.result.createObjectStore("clips", { keyPath: "id" });
      request.result.createObjectStore("videos");
      request.result.createObjectStore("frames");
    };
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
  return opening;
}

function read<T>(request: IDBRequest<T>) {
  return new Promise<T>((resolve, reject) => {
    request.onsuccess = () => resolve(request.result);
    request.onerror = () => reject(request.error);
  });
}

async function write(stores: string[], change: (transaction: IDBTransaction) => void) {
  const transaction = (await database()).transaction(stores, "readwrite");
  const completed = new Promise<void>((resolve, reject) => {
    transaction.oncomplete = () => resolve();
    transaction.onabort = () => reject(transaction.error ?? new Error("The browser could not save this change."));
  });
  try {
    change(transaction);
  } catch (error) {
    transaction.abort();
    await completed.catch(() => {});
    throw error;
  }
  await completed;
}

export async function loadWorkspace() {
  const tx = (await database()).transaction(["clips", "frames"], "readonly");
  const [clips, frames]: [Clip[], Frame[]] = await Promise.all([
    read(tx.objectStore("clips").getAll()),
    read(tx.objectStore("frames").getAll()),
  ]);
  return { clips, frames };
}

export async function loadVideo(id: string): Promise<File> {
  const file = await read((await database()).transaction("videos").objectStore("videos").get(id));
  if (!file) throw new Error("The source video is missing from browser storage.");
  return file;
}

export function addClip(clip: Clip, file: File) {
  return write(["clips", "videos"], tx => {
    tx.objectStore("clips").add(clip);
    tx.objectStore("videos").add(file, clip.id);
  });
}

export function saveClips(clips: Clip[]) {
  return write(["clips"], tx => {
    const store = tx.objectStore("clips");
    for (const clip of clips) store.put(clip);
  });
}

export function saveFrames(frames: Frame[]) {
  return write(["frames"], tx => {
    const store = tx.objectStore("frames");
    for (const frame of frames) store.put(frame, frameKey(frame.clipId, frame.time));
  });
}

export function saveFrame(frame: Frame) {
  return saveFrames([frame]);
}
