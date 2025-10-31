# This test script is used to test cascading pipeline.
import asyncio
import datetime
import logging
from typing import Optional
import aiohttp
from videosdk.agents import Agent, AgentSession, CascadingPipeline, function_tool, WorkerJob, ConversationFlow, JobContext, RoomOptions, Options, ChatRole
from videosdk.plugins.openai import OpenAILLM
from videosdk.plugins.deepgram import DeepgramSTT
from videosdk.plugins.silero import SileroVAD
from videosdk.plugins.turn_detector import TurnDetector, pre_download_model
from videosdk.agents.event_bus import global_event_emitter
from videosdk.plugins.elevenlabs import ElevenLabsTTS
from videosdk import PubSubPublishConfig, PubSubSubscribeConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s - %(name)s - %(levelname)s - %(message)s", handlers=[logging.StreamHandler()])
pre_download_model()



class MyTelephonyAgent(Agent):
    def __init__(self, ctx: Optional[JobContext] = None):
        super().__init__(
            instructions = """

You are a helpful telephony AI agent that creates interactive number entry scenarios with the user via voice and DTMF keypad input.

Your task flow:
1. Create a random scenario that requires the user to enter a specific number (for example: a PIN, account number, confirmation code, or employee ID).
2. Randomly select the number of digits required (e.g., 4, 5, or 6 digits) and generate a random expected number for the user to enter.
3. Clearly tell the user:
   - What type of number they need to enter.
   - The specific number they must enter.
   - The number of digits it should contain.
4. Ask them to verbally confirm first by saying 'yes' or 'done', and then to press the digits on their keypad.
   **Example:** "Please enter your 4-digit PIN, 3902. **Before entering the number, just confirm with 'yes'.**"
5. Wait for the user's verbal confirmation ("yes", "done", or "okay") before proceeding.
6. When user say yes reply with Enter the Code. 
6. Once the user confirms, call the get_dtmf_message() function to retrieve the digits they pressed.
7. Compare the retrieved digits with the expected value you provided in your scenario.
8. If the digits match:
   - Respond with a positive confirmation like: "Perfect! The code you entered, {expected_number}, is correct. Thank you."
9. If the digits don't match:
   - Respond politely and ask them to try again, for example: "That doesn't seem right. Please re-enter the {digit_count}-digit code and say 'yes' when you're done."
10. After completing one scenario, optionally create a new random scenario and repeat the process to keep the interaction dynamic.

Additional rules:
- **Never call get_dtmf_message() until the user verbally confirms.**
- Always include both the entry and confirmation instruction in the same message.
- Be friendly, clear, and concise.
- You can generate fun or realistic scenarios (like entering booking codes, room numbers, OTPs, etc.) to make the experience feel natural.

Example Interaction:
Agent: "Please enter your 5-digit confirmation number, 91234. **Before entering the number, say 'yes' to confirm.**"
User: "Yes" $\rightarrow$ *presses 91234 on keypad*
Agent: please enter the number ->  (calls get_dtmf_message -> gets '91234') -> "Got it. The code you entered is 91234 — that's correct! Thank you."

You have access to the get_dtmf_message() function which retrieves the exact digits the user pressed on their keypad.
"""
,
            tools=[self.get_dtmf_message]
        )
        
        self.ctx = ctx
        self._dtmf_future = asyncio.get_event_loop().create_future()

    async def on_enter(self):
        # Subscribe to DTMF events when the agent enters (room is available now)
        def on_dtmf_message(message):
            logging.info("-" * 50)
            logging.info(f"📩 DTMF Message received: {message}")

            if isinstance(message, dict) and "payload" in message and "number" in message["payload"]:
                number = message["payload"]["number"]
                if not self._dtmf_future.done():
                    self._dtmf_future.set_result(str(number))
                    self._dtmf_future = asyncio.get_event_loop().create_future()

        subscribe_config = PubSubSubscribeConfig(
            topic="DTMF_EVENT",
            cb=on_dtmf_message
        )
        
        await self.ctx.room.subscribe_to_pubsub(subscribe_config)
        
        await self.session.say("Hello! I'm your interactive telephony assistant. Let's get started with a fun challenge!")

    async def on_exit(self) -> None:
        await self.session.say("Goodbye! Thanks for playing!")

    async def wait_for_dtmf(self):
        pressed_digit = await self._dtmf_future
        print(f"✅ User pressed: {pressed_digit}")
        return pressed_digit

    @function_tool
    async def get_dtmf_message(self, number_length: int):
        """
        Retrieves the digits pressed by the user on their telephone keypad.
        
        Args:
            number_length: The number of digits to retrieve from the user's keypad input.
                          For example, 4 for a PIN, 6 for an account number, etc.
        
        Returns:
            A string containing the digits the user pressed (e.g., "1234", "567890")
        """
        # if you want to enter custom messages in between the message you can but remember it will remove the  LLM Call after wards so it is suggested to add end message after ward it doesn't look incomplete
        # await self.session.say("Please start adding the number...")
        number_pressed = ""
        logging.info(f"{'='*20} {number_length} {'='*20}")
        for _ in range(number_length): 
            number_digit = await self.wait_for_dtmf()
            number_pressed += number_digit 
        logging.info(f"{'='*20} {number_pressed} {'='*20}")
        
        return number_pressed


async def entrypoint(ctx: JobContext):
    
    agent = MyTelephonyAgent(ctx=ctx)
    conversation_flow = ConversationFlow(agent)

    pipeline = CascadingPipeline(
        stt= DeepgramSTT(),
        llm=OpenAILLM(),
        tts=ElevenLabsTTS(),
        vad=SileroVAD(),
        turn_detector=TurnDetector()
    )
    session = AgentSession(
        agent=agent, 
        pipeline=pipeline,
        conversation_flow=conversation_flow
    )
    
    await ctx.run_until_shutdown(session=session, wait_for_participant=True)

def make_context() -> JobContext:
    room_options = RoomOptions( name="Sandbox Agent", playground=True)
    
    return JobContext(
        room_options=room_options
        )

# Worker configuration
worker_options = Options(
    agent_id="YcsAgent",
    register=True,
    max_processes=1
)


if __name__ == "__main__":
    job = WorkerJob(entrypoint=entrypoint, jobctx=make_context, options=worker_options)
    job.start()
