/*
 * Log lines from the EE thread (or any hot path) without I/O on it (toolkit rule 1; the collection's G38, 2026-12-14;
 * the standing rule "no blocking I/O in hot paths", 2026-10-27).
 *
 * A port's diagnostic lines - God of War II's prompt log wrote one per HUD symbol change from the EE thread - are
 * formatted on the caller's thread and handed to one writer thread of the toolkit, which writes them to stderr in
 * order. God of War II had its own queue and thread for that (overrides.cpp PLog); every port gets this one.
 *
 *     ps2host::LogQueued("[prompt] slot %u symbol %s", slot, name);      // a newline is added
 *
 * The run's end (host Report) flushes the queue, so no line is lost at exit. Lines longer than 1023 bytes are cut.
 * ps2host::Note (run.h) stays for once-per-key notes that also go into the run's report.
 */
#ifndef PS2HOST_LOG_QUEUE_H
#define PS2HOST_LOG_QUEUE_H

namespace ps2host {

#if defined(__GNUC__) || defined(__clang__)
__attribute__((format(printf, 1, 2)))
#endif
void LogQueued(const char* format, ...);

/* Waits until every line queued so far is written (the run's end; a test). */
void FlushLogQueue();

}  // namespace ps2host

#endif
