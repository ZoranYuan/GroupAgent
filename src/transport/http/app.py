"""服务入口文件."""

from contextlib import AsyncExitStack, asynccontextmanager

from fastapi import APIRouter, FastAPI
from prometheus_client import make_asgi_app

from infra.kafka.index_consumer import start_consumer, stop_consumer
from infra.kafka.producer import start_producer, stop_producer
from infra.model.reranker_model_factory import get_message_reranker
from infra.mysql.database import close_mysql, init_tables
from infra.rag.vector.vector_store import close_vector_store, get_vector_index
from transport.grpc.client import close_grpc_client
from transport.http.exception_handlers import register_http_exception_handlers
from transport.http.routers.agent import router as agent_router


# FastAPI 启动时登记清理函数，关闭时统一执行
@asynccontextmanager
async def lifespan(app: FastAPI):
    async with AsyncExitStack() as stack:
        stack.push_async_callback(close_mysql)
        stack.push_async_callback(close_grpc_client)
        stack.push_async_callback(close_vector_store)

        # 启动时建表（幂等），确保 父块索引表存在。
        await init_tables()

        # 启动时完成模型和向量客户端初始化，避免首个请求承担冷启动耗时。
        await get_vector_index()
        await get_message_reranker()

        # 【简历对照点 · Kafka 异步索引链路装配】
        # producer 供主链路发事件；consumer 作为后台任务消费事件建索引。
        # 二者放 lifespan 内便于本地验证；要拆独立 worker 进程时，直接复用
        # index_consumer 的 _consume_loop 即可，生产侧代码无需改动。
        await start_producer()
        consumer_task = await start_consumer()
        stack.push_async_callback(stop_consumer, consumer_task)
        stack.push_async_callback(stop_producer)

        yield


app = FastAPI(title="Group Agent", lifespan=lifespan)
register_http_exception_handlers(app)
app.mount("/metrics", make_asgi_app())

api_router = APIRouter(prefix="/api/v1")
api_router.include_router(agent_router)

app.include_router(api_router)
