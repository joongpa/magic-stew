import type { SolveRange } from "./solve-range";
import type { SourceCrop } from "./source-crop";

export interface VideoSetup {
  range: SolveRange;
  crop?: SourceCrop;
  scramble: string;
}

interface StoredVideo {
  id: string;
  file: File;
}

interface StoredSetup extends VideoSetup {
  id: string;
}

/** Keep the large source file separate from frequently edited setup fields. */
export class VideoSessionStorage {
  private database?: Promise<IDBDatabase>;

  private open() {
    return this.database ??= new Promise<IDBDatabase>((resolve, reject) => {
      const request = indexedDB.open("live-recognition-video", 1);
      request.onupgradeneeded = () => request.result.createObjectStore("current");
      request.onsuccess = () => {
        const db = request.result;
        db.onversionchange = () => { db.close(); this.database = undefined; };
        resolve(db);
      };
      request.onerror = () => reject(request.error);
    }).catch(error => {
      this.database = undefined;
      throw error;
    });
  }

  private async transaction<T>(mode: IDBTransactionMode, use: (store: IDBObjectStore) => () => T): Promise<T> {
    const database = await this.open();
    return new Promise((resolve, reject) => {
      const transaction = database.transaction("current", mode);
      try {
        const result = use(transaction.objectStore("current"));
        transaction.oncomplete = () => resolve(result());
        transaction.onabort = () => reject(transaction.error ?? new Error("Video storage was interrupted."));
      } catch (error) {
        transaction.abort();
        reject(error);
      }
    });
  }

  load(): Promise<(StoredVideo & { setup: VideoSetup }) | undefined> {
    return this.transaction("readonly", store => {
      const video = store.get("video") as IDBRequest<StoredVideo | undefined>;
      const setup = store.get("setup") as IDBRequest<StoredSetup | undefined>;
      return () => {
        const file = video.result;
        const settings = setup.result;
        if (file && settings && file.id === settings.id) return { ...file, setup: settings };
      };
    });
  }

  save(id: string, file: File, setup: VideoSetup): Promise<void> {
    return this.transaction("readwrite", store => {
      store.put({ id, file }, "video");
      store.put({ ...setup, id }, "setup");
      return () => {};
    });
  }

  updateSetup(id: string, setup: VideoSetup): Promise<void> {
    return this.transaction("readwrite", store => {
      const previous = store.get("setup") as IDBRequest<StoredSetup | undefined>;
      previous.onsuccess = () => {
        if (previous.result?.id === id) store.put({ ...setup, id }, "setup");
      };
      return () => {};
    });
  }

  clear(): Promise<void> {
    return this.transaction("readwrite", store => {
      store.clear();
      return () => {};
    });
  }
}
