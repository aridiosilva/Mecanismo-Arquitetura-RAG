# Mecanismo-Arquitetura-RAG

Repositório público para o mecanismo de arquitetura RAG.

## To-Do List Application

A simple, client-side to-do list app that persists tasks in the browser's local storage.

### Features

- Add tasks via text input (press **Enter** or click **Add**)
- Mark tasks as complete / incomplete with a checkbox
- Delete individual tasks
- Tasks are saved in `localStorage` and survive page refreshes

### How to Run

No build step or server is required. Just open the file in any modern browser:

```bash
# Option 1 – open directly
open index.html

# Option 2 – serve locally (optional, e.g. with Python)
python3 -m http.server 8080
# then visit http://localhost:8080
```
