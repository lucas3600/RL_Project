from generals.remote.generalsio_client import *
from generals.agents.expander_agent import *
from generals.agents.GRUAgent import GRUTrueAgent

#Un exemple de partie en ligne : https://generals.io/replays/uP92tieCw
#Et un autre : https://generals.io/replays/U-EdxELFo

gruAgent = GRUTrueAgent()
client = GeneralsIOClient(gruAgent,"GOOOOOOOOOOD",True)
# client.register_agent("Steeve2")
client.join_1v1_queue()
# client.join_private_lobby("jc0w")
# client._status = "game"
# last_send_time = time.time()
# while True:
#     event, *data = client.receive()
#     print(event)
#     if time.time() - last_send_time > 2:
#         client.emit("set_force_start", (client.queue_id, True))
#         last_send_time = time.time()
#     if event == "game_start":ju
#         client._status = "game"
#         client._initialize_game(data)
#         client._play_game()
#         break
