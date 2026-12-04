/**
 * The only bridge the settings page gets.
 *
 * No filesystem, no child processes, no network: four narrow calls to the main
 * process, which owns the daemon and its preferences.
 */
const { contextBridge, ipcRenderer } = require("electron");

contextBridge.exposeInMainWorld("alphaai", {
  state: () => ipcRenderer.invoke("alphaai:state"),
  save: (prefs) => ipcRenderer.invoke("alphaai:save", prefs),
  restart: () => ipcRenderer.invoke("alphaai:restart"),
  open: () => ipcRenderer.invoke("alphaai:open"),
});
