# Practical Work – PPO

Diese praktische Arbeit (7,5 ECTS) untersucht Proximal Policy Optimization (PPO).

## Roadmap

1. **CleanRL PPO auf `LunarLander-v3` ausführen.** `ppo.py` mit mehreren Zufallsseeds trainieren und die Lernkurven als Referenz aufzeichnen. [CleanRL-Implementierung](https://github.com/vwxyzjn/cleanrl/blob/master/cleanrl/ppo.py)

   Nach dem Auschecken im Projektordner mit `uv` eine lokale `.venv` aus `uv.lock` erstellen und einen kurzen Lauf starten. [uv installieren](https://docs.astral.sh/uv/getting-started/installation/)

   ```sh
   uv sync --locked
   uv run --locked python ppo.py --env-id LunarLander-v3 --total-timesteps 10240 --seed 1 --no-cuda
   ```

2. **PPO in PyTorch implementieren.** Die eigene Implementierung für Gymnasium-Umgebungen mit diskretem Aktionsraum (`Discrete`) und vektorförmigem Beobachtungsraum (`Box`) auslegen. [13 Core Implementation Details von Spinning Up](https://spinningup.openai.com/en/latest/algorithms/ppo.html) (optional)


3. **Die eigene Implementierung auf `LunarLander-v3` testen.** Mit denselben Zufallsseeds und demselben Budget an Umgebungsschritten wie CleanRL trainieren. Den episodischen Return über die Umgebungsschritte, die Streuung zwischen den Läufen und die Trainingsdauer vergleichen. [Gymnasium-Dokumentation](https://gymnasium.farama.org/environments/box2d/lunar_lander/)
4. **PPO auf kontinuierliche Aktionsräume erweitern.** Die Erweiterung auf einer Umgebung mit `Box`-Aktionsraum testen, zum Beispiel `CarRacing-v3` mit `continuous=True`. Für dieses Beispiel auch RGB-Bilder als Beobachtungen verarbeiten. [Gymnasium-Dokumentation](https://gymnasium.farama.org/environments/box2d/car_racing/)
