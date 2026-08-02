# bhop_env

PPO model that learns to bunnyhop on fastrun

Started as an attempt to teach an ml model to surf - original process used a modded server that outputted player coordinates to a db, then as a udp stream, with a virtual controller to control movement.

That was too much.

This uses only observable memory addresses (no middle man) and direct input to the game.  Much faster.

<video src="test-run.mp4" controls width="700"></video>

## Quickstart

Ensure everything's gonna work
```bash
uv sync
make test                    # offline checks, no game needed, should just pass
```

Then launch the game and
```bash
make check-live               # pokes the game, tells you if the memory offsets still work
make ppo                      # PPO from the BC-pretrained policy
make run                      # watch it attempt a run
```

There's a lot of stuff in here that is unfinished.  Seeding from demos is one of them.  PAY IT NO MIND.