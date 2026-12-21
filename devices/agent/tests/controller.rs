//! Handoff at a committed boundary, including interruption inside a device effect.

use std::{
    future::{pending, ready, Future},
    marker::PhantomData,
};

use acton_ai_core::{Reply, ToolCode};
use acton_ai_device::{
    Agent, Answer, Call, Decision, Error, Limits, Outcome, Request, Response, Step, Stop, Tools,
    TurnKey,
};
use acton_core::{
    link::{Frame, MAX_FRAME_LEN},
    routing::{ActorRef, Client, Error as LinkError, Exchange},
    storage::{RamFlash, Scope},
    Actor, Control, Mailbox, ReplySlot,
};
use acton_reactive::distributed::DeviceGateway;

const PARTITION: Scope = Scope::new([3; 16]);
const URI: &str = "agent://lab.example/ai/round_01h455vb4pex5vsknk084sn02q";
fn key() -> TurnKey {
    TurnKey::new(1, [7; 10]).unwrap()
}
fn limits() -> Limits {
    Limits::new(2, 1).unwrap()
}

struct DeviceTools {
    calls: u8,
    suspend: bool,
}

impl Tools for DeviceTools {
    fn decide(&mut self, call: Call) -> Decision {
        assert_eq!((call.tool().get(), call.argument()), (1, 9));
        Decision::Local { idempotent: false }
    }
    async fn execute(&mut self, _: Call) -> Outcome {
        self.calls += 1;
        if self.suspend {
            pending().await
        } else {
            Outcome::Value(42)
        }
    }
}

// The mailbox owns the first proposal. The remainder of this scripted
// history is uniquely determined by the pending report and turn key.
struct First<'a>(PhantomData<&'a ()>);
impl<'a> Actor for First<'a> {
    type Message = acton_core::Call<'a, Step>;
    fn handle(&mut self, call: Self::Message) -> impl Future<Output = Control> {
        let Step(request) = call.request;
        assert!(matches!(request,Request::Infer(r) if r.number()==1 && r.key()==key()));
        let reply = Reply::Tool {
            tool: ToolCode::new(1).unwrap(),
            argument: 9,
        };
        call.responder
            .reply(Answer(Response::new(request, reply).unwrap()))
            .unwrap();
        ready(Control::Stop)
    }
}

struct Link(DeviceGateway<64>);
impl Exchange for Link {
    async fn exchange(
        &mut self,
        request: Frame<'_>,
        response: &mut [u8; MAX_FRAME_LEN],
    ) -> Result<usize, LinkError> {
        self.0.exchange(request, response).await
    }
}

fn service(expected: Outcome) -> Client<Link, 64> {
    let mut gateway = DeviceGateway::new();
    gateway
        .register::<Step, _, _>(URI, move |Step(request)| async move {
            let reply = match request {
                Request::Report(call, outcome)
                    if call.round().key() == key() && outcome == expected =>
                {
                    Reply::NextRound
                }
                Request::Infer(round) if round.key() == key() && round.number() == 2 => {
                    Reply::Answer
                }
                _ => panic!("unexpected operation {request:?}"),
            };
            Ok(Answer(Response::new(request, reply).unwrap()))
        })
        .unwrap();
    Client::new(Link(gateway), 1).unwrap()
}

async fn handoff(interrupt: bool) {
    let mut device = Agent::create(RamFlash::<128>::new(), PARTITION, key(), limits()).unwrap();
    let slot = ReplySlot::new();
    let mailbox = Mailbox::<_, 1>::new();
    let (handle, inbox) = mailbox.open().unwrap();
    let link = service(if interrupt {
        Outcome::Uncertain
    } else {
        Outcome::Value(42)
    });
    let mut host = ActorRef::local(&handle, &slot);
    let mut tools = DeviceTools {
        calls: 0,
        suspend: interrupt,
    };
    let mut first = First(PhantomData);
    if interrupt {
        // Run the first request, then cancel only after the local effect
        // was admitted. The second branch is immediately ready.
        let mut driver = std::pin::pin!(device.run(&mut host, &mut tools));
        tokio::select! {
            biased;
            result=&mut driver=>panic!("early result {result:?}"),
            _=inbox.run(&mut first)=>{},
        }
        tokio::select! {
            biased;
            result=&mut driver=>panic!("early result {result:?}"),
            ()=ready(())=>{},
        }
    } else {
        let (result, _) = tokio::join!(device.run(&mut host, &mut tools), inbox.run(&mut first));
        assert_eq!(result, Err(Error::Actor(LinkError::Unavailable)));
    }
    assert_eq!(tools.calls, 1);
    let mut device = Agent::resume(device.into_flash(), PARTITION, key(), limits()).unwrap();
    host.bind_remote(&link, URI).unwrap();
    assert_eq!(
        device.run(&mut host, &mut tools).await.unwrap(),
        Stop::Answered
    );
    assert_eq!(tools.calls, 1);
    // A terminal checkpoint must need neither a host nor another tool.
    host.bind_local(&handle, &slot);
    let mut device = Agent::resume(device.into_flash(), PARTITION, key(), limits()).unwrap();
    assert_eq!(
        device.run(&mut host, &mut tools).await.unwrap(),
        Stop::Answered
    );
}

#[tokio::test]
async fn a_saved_local_result_can_continue_at_the_remote_binding() {
    handoff(false).await;
}

#[tokio::test]
async fn an_interrupted_nonrepeatable_action_reports_uncertainty_without_a_second_effect() {
    handoff(true).await;
}

#[tokio::test]
async fn cancellation_is_durable_and_terminal_even_if_the_host_is_unavailable() {
    let mut device = Agent::create(RamFlash::<128>::new(), PARTITION, key(), limits()).unwrap();
    device.cancel().unwrap();
    let flash = device.into_flash();
    assert!(Agent::resume(flash.clone(), PARTITION, key(), Limits::new(1, 1).unwrap()).is_err());
    let mut device = Agent::resume(flash, PARTITION, key(), limits()).unwrap();
    let mut tools = DeviceTools {
        calls: 0,
        suspend: false,
    };
    let link = service(Outcome::Failed);
    let mut host = ActorRef::<Step, _, 64>::remote(&link, URI).unwrap();
    assert_eq!(
        device.run(&mut host, &mut tools).await.unwrap(),
        Stop::Cancelled
    );
    assert_eq!(tools.calls, 0);
}
