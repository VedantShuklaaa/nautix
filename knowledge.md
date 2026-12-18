# Nautix Test Knowledge Base

# Aster Distributed Job Processing System

Aster is a distributed job-processing platform designed to execute background tasks across multiple worker machines. It consists of an API gateway, a job scheduler, a Redis-based message queue, worker processes, and a PostgreSQL database.

The API gateway accepts job submissions and assigns each job a unique UUID. The scheduler determines when a job should execute and publishes eligible jobs to the Redis queue. Workers consume jobs, execute their assigned tasks, and report execution results to the API gateway. PostgreSQL stores job metadata and execution history.

Aster uses Rust for its API gateway and worker services. Redis handles temporary job distribution, while PostgreSQL provides durable storage.

***

# Aster Job Lifecycle

Every job in Aster follows a defined lifecycle consisting of five states: Pending, Queued, Running, Completed, and Failed.

Pending means the API has accepted the job but the scheduler has not yet published it to the queue. Queued means the job is waiting for an available worker. Running means a worker has claimed the job and started execution. Completed indicates successful execution. Failed indicates that execution terminated unsuccessfully.

A job can transition from Pending to Queued, Queued to Running, and Running to either Completed or Failed. Failed jobs can be retried if their retry count is below the configured maximum.

The default maximum retry count is three. After exhausting all retries, a job is marked permanently failed and moved to the dead-letter queue.

***

# Aster Queue Architecture

Aster uses Redis Streams instead of a traditional Redis List for job distribution. Redis Streams provide persistent message entries and consumer group functionality.

The worker fleet operates as a Redis consumer group named aster-workers. Each worker has a unique consumer identifier. When a worker reads a job, it becomes responsible for processing that entry.

If a worker crashes before acknowledging a completed job, the entry remains in the pending entries list. Another worker can claim abandoned entries after a timeout of 60 seconds.

This recovery mechanism prevents jobs from remaining permanently assigned to unavailable workers. Redis Streams also allow Aster to inspect pending entries and monitor consumer activity.

***

# Aster Database Architecture

Aster uses PostgreSQL as its primary persistent database. The jobs table stores the job UUID, task type, serialized payload, current status, retry count, creation timestamp, and completion timestamp.

The job\_events table stores execution history. Each event contains a job UUID, event type, worker identifier, and event timestamp.

The jobs table has an index on the status and created\_at columns to accelerate queries that retrieve pending and recently submitted jobs.

The job\_events table uses the job UUID as a foreign key referencing the jobs table. This relationship allows the system to retrieve the complete execution history of a specific job.

Redis is not treated as the source of truth for completed job records. PostgreSQL remains the authoritative storage layer.

***

# Aster Worker Execution Model

Aster workers are implemented using Rust and Tokio. Each worker process runs an asynchronous event loop that continuously polls Redis Streams for available jobs.

A worker supports a maximum of 32 concurrent job executions. When all execution slots are occupied, the worker stops requesting additional jobs until an execution slot becomes available.

Each job execution has a default timeout of 120 seconds. If execution exceeds this timeout, the worker cancels the task and reports a timeout failure.

Workers use structured logging with a correlation ID matching the job UUID. This allows operators to trace a job across API requests, queue operations, and worker execution.

***

# Aster Reliability and Failure Recovery

Aster uses at-least-once delivery semantics. A job may be delivered more than once if a worker completes execution but crashes before acknowledging the Redis entry.

To prevent duplicate side effects, tasks that perform external operations must use an idempotency key derived from the job UUID.

The scheduler periodically checks for jobs that have remained in the Queued state for more than five minutes. If such a job has no corresponding active Redis entry, the scheduler republishes it.

The dead-letter queue stores jobs that have exhausted their retry attempts. Operators can inspect failed jobs and manually trigger a replay after correcting the underlying problem.

***

# Aster Performance Configuration

The default Aster deployment consists of two API gateway instances, one scheduler instance, and four worker instances.

Each worker supports 32 concurrent executions, giving the deployment a theoretical maximum of 128 concurrent job executions.

The Redis instance is configured with a maximum memory allocation of 2 GB. PostgreSQL uses a connection pool with a maximum of 20 connections per API gateway instance.

The scheduler checks for eligible pending jobs every two seconds. Worker polling uses a blocking Redis Streams read with a maximum blocking duration of five seconds.

These values represent the default deployment configuration and can be modified through environment variables.
