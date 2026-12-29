/*
    Copyright (C) 2026 the DCP-o-matic Slang GPU integration

    This file is part of DCP-o-matic.

    DCP-o-matic is free software; you can redistribute it and/or modify
    it under the terms of the GNU General Public License as published by
    the Free Software Foundation; either version 2 of the License, or
    (at your option) any later version.

    DCP-o-matic is distributed in the hope that it will be useful,
    but WITHOUT ANY WARRANTY; without even the implied warranty of
    MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
    GNU General Public License for more details.

    You should have received a copy of the GNU General Public License
    along with DCP-o-matic.  If not, see <http://www.gnu.org/licenses/>.

*/


/** @file  src/wx/slang_simple_panel.h
 *  @brief SlangSimplePanel: the simplified "make me a DCP" interface.
 */


#ifndef DCPOMATIC_SLANG_SIMPLE_PANEL_H
#define DCPOMATIC_SLANG_SIMPLE_PANEL_H


#ifdef DCPOMATIC_SLANG


#include "timecode.h"
#include "lib/change_signaller.h"
#include "lib/dcpomatic_time.h"
#include "lib/film_property.h"
#include "lib/job.h"
#include <dcp/warnings.h>
LIBDCP_DISABLE_WARNINGS
#include <wx/wx.h>
LIBDCP_ENABLE_WARNINGS
#include <boost/filesystem.hpp>
#include <boost/signals2.hpp>
#include <memory>
#include <vector>


class CheckBox;
class Choice;
class Content;
class Film;
class JobManagerView;
class SlangAudioAnalyseJob;
class SlangAudioPipelineView;
class SlangCard;
class SlangDropArea;
class SlangFlatButton;
class wxScrolledWindow;
class wxSizerItem;


/** @class SlangSimplePanel
 *  @brief The simplified interface: pick a video, optionally some subtitles,
 *  say where the DCP should go, watch what happens to the audio, press one
 *  button.
 *
 *  It drives the same Film and the same jobs the full interface does -- it is a
 *  different front end onto the existing project, not a parallel pipeline -- so
 *  a film built here opens unchanged in the full editor (View -> Simplified
 *  interface, or the Advanced button, switches between them at any time).
 *
 *  The audio analysis is not something this screen starts: Film::maybe_add_content
 *  already runs the GPU auto-gain pass the moment content lands, so by the time
 *  the video has finished being examined the measurement is usually already in
 *  flight.  This panel watches the JobManager for that job and mirrors it into
 *  the pipeline view.
 */
class SlangSimplePanel : public wxPanel
{
public:
	explicit SlangSimplePanel(wxWindow* parent);

	void set_film(std::shared_ptr<Film> film);

	/** Called when the panel becomes (or stops being) the visible interface. */
	void set_active(bool active);

	void set_general_sensitivity(bool sensitive);

	/** The user wants the full interface. */
	boost::signals2::signal<void ()> Advanced;
	/** The user pressed New: drop the current project (the host offers to save
	 *  it first) and be the fresh session this screen opens as -- empty, no
	 *  questions, the next project starting when its first video is added
	 *  (@ref ensure_film asks where the DCP goes then).  Distinct from @ref
	 *  NewFilm, which is this panel's own plumbing for a destination it has
	 *  ALREADY chosen; this one asks the host to clear the film, because with
	 *  no menu bar in this mode the button is the only way to reach it. */
	boost::signals2::signal<void ()> NewProject;
	/** Asks the host to create a film in this directory and hand it back via
	 *  set_film(); the panel needs a film before it can hold any content. */
	boost::signals2::signal<void (boost::filesystem::path)> NewFilm;
	/** Asks the host to OPEN an existing project from this directory (its
	 *  metadata.xml) and hand it back via set_film() -- the "Open the existing
	 *  project" answer of the already-a-project dialog in ensure_film(). */
	boost::signals2::signal<void (boost::filesystem::path)> OpenFilm;
	/** The user pressed "Create DCP". */
	boost::signals2::signal<void ()> MakeDCP;

private:
	void build();
	wxWindow* build_header(wxWindow* parent);
	/** The bar across the bottom, holding the one action the screen exists for.
	 *  It is a child of the panel rather than of the scroller so that it cannot
	 *  scroll out of sight -- see the definition. */
	wxWindow* build_footer(wxWindow* parent);
	void build_video_card(wxWindow* parent, wxSizer* sizer);
	void build_subtitle_card(wxWindow* parent, wxSizer* sizer);
	void build_output_card(wxWindow* parent, wxSizer* sizer);
	void build_audio_card(wxWindow* parent, wxSizer* sizer);
	/** The job list, at the end of the column.  Hidden until there is a job to
	 *  report, so the first screen a user sees is four cards and a button
	 *  rather than an empty box a screen tall. */
	void build_progress_card(wxWindow* parent, wxSizer* sizer);

	void video_dropped(std::vector<boost::filesystem::path> paths);
	void subtitles_dropped(std::vector<boost::filesystem::path> paths);
	/** Reveal or hide the Subtitles card's drop area and file list with the
	 *  "this DCP has subtitles" box. */
	void subtitles_set_changed();
	void choose_video();
	/** Swap the film's picture (and any bare sound) for a different file --
	 *  which is what a button labelled "Replace" has to do.  Nothing is removed
	 *  until the user has actually chosen a replacement. */
	void replace_video();
	void choose_subtitles();
	void content_type_changed();
	/** Reveal or hide the Video card's advanced rows (the screen-shape
	 *  choice), refitting the scroller so the newly shown rows are not left
	 *  below the fold. */
	void toggle_video_advanced();
	/** Write the DCP's screen shape -- the container its picture plays in,
	 *  "185" (Flat, 1.85) or "239" (Scope, 2.39) -- as an explicit USER
	 *  choice.  The film guesses the container from the video whenever its
	 *  content changes (Film::maybe_set_container_and_resolution), and only
	 *  an explicit choice stops that guess, so writing it any other way
	 *  would let the next Replace... quietly flip a Scope back to Flat. */
	void set_screen_shape(std::string container_id);
	/** The single owner of the screen-shape row's state: reads the film's
	 *  container, never a cached member, so a container guessed from new
	 *  content or set in the full interface cannot leave the buttons
	 *  asserting a shape the export will not make. */
	void update_screen_shape();
	/** @return the film's last frame as a DCPTime, or DCPTime() if there is no
	 *  film or no length yet. */
	dcpomatic::DCPTime last_frame_time() const;
	/** @return true if the film's content kind is one SMPTE Bv2.1 requires
	 *  end-credit markers on -- i.e. a feature.  dcpverify reports a feature
	 *  CPL with no FFEC and no FFMC as two Bv2.1 errors, and the simplified
	 *  interface had no way at all to set them (the full interface's Markers
	 *  dialog is not reachable from here), so every feature it made failed
	 *  verification.  The question is no longer asked -- the default is
	 *  assumed and written -- but this is still what decides whether the
	 *  default applies. */
	bool needs_credit_markers() const;
	/** Pick the language of the soundtrack, or clear it again.  Optional: the
	 *  DCP name carries XX for "not specified", which is a legitimate answer
	 *  and the one a film gets until someone says otherwise. */
	void choose_audio_language();
	void clear_audio_language();
	/** Write the smart-centre mix angle (0 = off, 30 = soft, 45 = hard) to the
	 *  config, refresh the Sound card's segmented choice and the pipeline
	 *  picture, and re-measure the mix -- the angle changes what the analysis
	 *  measures, so leaving the old peak standing would level the film against
	 *  a mix that no longer exists. */
	void set_mix_angle(int angle_deg);
	/** The single owner of the segmented choice's state: reads the config,
	 *  never a cached member, so a config written by anything else cannot
	 *  leave the buttons asserting a mix the export will not make. */
	void update_mix_angle();
	/** Pick the language of one subtitle file (its own, not the film's). */
	void choose_subtitle_language(std::weak_ptr<Content> content);
	/** Open the Settings screen: the answers that are the same for every DCP
	 *  (ISDCF studio and facility codes, issuer/creator, the defaults new
	 *  projects start with, the bit-rate ceiling, and the GPU encoder).
	 *
	 *  This mode has no menu bar, so Preferences is unreachable from it -- which
	 *  meant the simplified interface could only ever make packages carrying the
	 *  "no registered code" sentinels and DCP-o-matic's own issuer string. */
	void open_settings();
	void change_output_folder();
	/** Rename the film, which is what the DCP will be called.  It is named
	 *  after the video file until someone says otherwise, and until this
	 *  existed there was no "otherwise" in this interface. */
	void title_changed();
	void update_title();
	/** Put the current output folder's path on the system clipboard.  A no-op
	 *  (never an empty-string copy) if there is no film or no directory yet --
	 *  update_output_card() is what keeps the button reachable only when there
	 *  is something real to copy. */
	void copy_output_path();
	void remove_video();
	void remove_subtitle(std::weak_ptr<Content> content);
	void create_dcp();
	/** @return true if a DCP is being written from this film right now.
	 *
	 *  The one place this question is asked from.  It walks JobManager::get(),
	 *  so it may ONLY be called from a context holding no JobManager or Job lock
	 *  -- i.e. from a user action, never from a job signal.  set_general_
	 *  sensitivity() deliberately does not use it: the host already tells this
	 *  panel when an export owns the film, and re-deriving it under
	 *  ActiveJobsChanged is how the UI thread deadlocked against itself before. */
	bool export_in_flight() const;
	/** Note that the export this screen queued has finished, so the footer can
	 *  offer the folder it wrote.  Called on idle (never under a JobManager or
	 *  Job lock) from refresh_after_jobs().
	 *
	 *  Watched rather than re-derived: JobManager::get() still lists the export
	 *  a PREVIOUS session made, so a scan would announce "your DCP is ready"
	 *  about a job that finished days ago the moment this screen opened. */
	void observe_export_finished();
	/** Show the project folder in the desktop's file manager -- the DCP is
	 *  written inside it, so this is what "where did my DCP go?" means. */
	void open_output_folder();
	/** Run on idle after any ActiveJobsChanged: advances the export-done state
	 *  and then refreshes the action row.  Kept separate from jobs_changed()
	 *  because that one runs under JobManager's own lock. */
	void refresh_after_jobs();
	/** The single owner of the output "Change..." button's enabled state; two
	 *  copies of this predicate had already drifted apart. */
	void update_output_change_enabled();
	/** The single owner of the output "Copy Path" button's enabled state --
	 *  same reason as update_output_change_enabled() above, except this
	 *  predicate also needs the directory's presence, so it can't just reuse
	 *  that function. Call from both set_general_sensitivity() and
	 *  update_output_card(), never inline the predicate at either call site. */
	void update_output_copy_path_enabled();
	/** @return where the project should live if the user picked @p chosen as
	 *  the output folder: @p chosen itself when it is new or empty, otherwise a
	 *  subfolder of it named after @p stem_hint (or, when that is empty, the
	 *  film) -- see the definition for why a non-empty folder must never be
	 *  used directly.  boost::none if no free name could be found -- the caller
	 *  must NOT fall back to a colliding path, because the move's failure
	 *  rollback deletes whatever it is given. */
	boost::optional<boost::filesystem::path> project_folder_for(boost::filesystem::path const& chosen, std::string const& stem_hint = std::string()) const;
	/** Bring a pre-2026-07-25 mono mapping onto the upmixer's mono leg and
	 *  re-measure, so what this screen draws matches what the export makes. */
	void migrate_mono_mapping();

	/** Make sure there is a film to put content into.  With no project yet,
	 *  asks where the DCP should go and creates the project folder there --
	 *  every project file (metadata.xml, the log, the analysis cache, the DCP
	 *  itself) is written into that folder, and the import-time audio analysis
	 *  starts as soon as the content lands, so the question cannot wait for
	 *  the output card.  @param as_subtitles true when the content that
	 *  triggered this is a subtitle file, so a subfolder inside a non-empty
	 *  pick is named "DCP" rather than after a .srt.  @return false if the
	 *  user cancelled or no film could be made; the caller aborts the add,
	 *  leaving nothing behind. */
	bool ensure_film(boost::filesystem::path const& first_content, bool as_subtitles = false);
	void add_paths(std::vector<boost::filesystem::path> paths, bool as_subtitles);

	void film_changed(ChangeType type, FilmProperty property);
	void film_content_changed(ChangeType type, int property);
	void job_added(std::weak_ptr<Job> job);
	/** Whether a JobManager job belongs to the film this screen is showing.
	 *  Job no longer knows its film (upstream 2.19 made Job film-less), so the
	 *  job types this screen reports on are asked instead: the export and the
	 *  Slang jobs still hold theirs, and the film remembers the examine jobs
	 *  it started.  Anything else counts as another window's.  Walks no job
	 *  list itself, so it is safe wherever JobManager::get() already is. */
	bool job_is_this_films(std::shared_ptr<const Job> job);
	void jobs_changed();
	void poll_analysis();
	void analysis_finished(Job::Result result, std::weak_ptr<SlangAudioAnalyseJob> job);

	/** Apply the choices the simplified interface makes on the user's behalf:
	 *  use added subtitles as open subtitles, and give a mono/stereo source the
	 *  smart-centre L/C/R mix before the audio is measured. */
	void apply_simple_defaults();

	void update_video_card();
	void update_subtitle_card();
	void update_output_card();
	void update_content_type();
	/** Write the end-credit markers a feature CPL is required to carry (SMPTE
	 *  Bv2.1), at the film's last frame -- the "credits end with the movie"
	 *  default this screen assumes rather than asking about.  Fills in only
	 *  what is missing, so a marker set in Advanced survives, and clamps one
	 *  that the film has since got shorter than. */
	void update_credits();
	void update_audio_language();
	void update_action_row();
	void update_all();

	void content_layout_changed();
	void save();
	void resized();

	/** Focus the control the user's next step is on: the drop area while there
	 *  is no video, otherwise the one action the screen exists for.  Called
	 *  whenever this screen becomes active or its film changes, so keyboard
	 *  focus never sits on a hidden control or on the header's Settings. */
	void focus_first_step();

	std::shared_ptr<Film> _film;
	bool _active = false;
	bool _sensitive = true;
	/** set_use() re-enters apply_simple_defaults() through the synchronous
	 *  ContentChange signal; the outer call is the one whose result is kept. */
	bool _applying_defaults = false;
	/** True while choose_subtitle_language() is writing a language to every
	 * text track of one file: each write's synchronous ContentChange must
	 * not rebuild the subtitle list (see content_layout_changed). */
	bool _setting_subtitle_language = false;

	wxScrolledWindow* _scroller = nullptr;
	wxSizerItem* _left_margin = nullptr;
	wxSizerItem* _right_margin = nullptr;

	SlangCard* _video_card = nullptr;
	SlangDropArea* _video_drop = nullptr;
	/** Held so set_general_sensitivity() can reach them.  They were locals, and
	 *  therefore stayed live through an export: Remove during a 40-minute
	 *  transcode empties the playlist the running Player is reading from. */
	SlangFlatButton* _video_replace = nullptr;
	SlangFlatButton* _video_remove = nullptr;
	wxPanel* _video_details = nullptr;
	wxStaticText* _video_name = nullptr;
	wxStaticText* _video_summary = nullptr;
	wxStaticText* _video_encoding = nullptr;
	/** What this DCP is -- feature, short, clip, trailer... -- which becomes the
	 *  FTR/SHR/CLP part of its name and the CPL's ContentKind. */
	Choice* _content_type = nullptr;
	/** The Video card's advanced rows, revealed by the "Advanced options"
	 *  button.  A wxPanel rather than loose widgets so one Show()/Hide()
	 *  moves the whole group, and the button does not need a member: it only
	 *  rearranges this screen, so unlike the row inside it there is nothing
	 *  to grey out during an export. */
	wxPanel* _video_advanced = nullptr;
	bool _advanced_shown = false;
	/** The screen shape the DCP plays in: Flat (1.85, 1998x1080) or Scope
	 *  (2.39, 2048x858), as a segmented control of two flat buttons whose
	 *  selected member is PRIMARY -- the same shape as the Sound card's
	 *  Centre mix row.  The state lives in the film's container: there is
	 *  deliberately no cached member to go stale, update_screen_shape()
	 *  reads the film every time.  Unlike the mix angle this is a film
	 *  property, so it is per-project and saved the moment it is chosen. */
	SlangFlatButton* _screen_flat = nullptr;
	SlangFlatButton* _screen_scope = nullptr;

	/* There are deliberately no end-credit widgets: the markers a feature CPL
	 * must carry (SMPTE Bv2.1's FFEC/FFMC) are written by update_credits() at
	 * the film's last frame, which is the answer this screen assumes rather
	 * than asking.  The state lives entirely in the film's markers -- there is
	 * no separate "no credits" flag to keep in step with them, because a
	 * second source of truth would go stale the moment the film's length
	 * changed. */
	SlangCard* _subtitle_card = nullptr;
	SlangDropArea* _subtitle_drop = nullptr;
	/** The "this DCP has subtitles" box.  Subtitles are optional, so the whole
	 *  component -- the drop area and the file list -- stays out of the way
	 *  until this is ticked.  It ticks itself when subtitle content is there
	 *  (a re-opened project, a file dropped anywhere on this screen) and never
	 *  un-ticks itself, so a user mid-way through choosing files is not
	 *  interrupted. */
	CheckBox* _subtitles_set = nullptr;
	wxPanel* _subtitle_list = nullptr;
	wxSizer* _subtitle_list_sizer = nullptr;
	/** Every per-file button of the CURRENT list -- "set language" AND "remove"
	 *  -- so a sensitivity change can reach them without rebuilding it.
	 *  Borrowed pointers: the sizer owns the buttons, and this is emptied before
	 *  it destroys them. */
	std::vector<SlangFlatButton*> _subtitle_row_buttons;

	SlangCard* _output_card = nullptr;
	/** What the DCP is called.  Not a mirror of the film's name kept in step by
	 *  hand: update_title() writes the film's current name into it, and
	 *  title_changed() writes the box back, so the film stays the one source of
	 *  truth. */
	wxTextCtrl* _title = nullptr;
	wxStaticText* _output_path = nullptr;
	wxStaticText* _output_dcp = nullptr;
	SlangFlatButton* _output_change = nullptr;
	/** Copies _output_path's text to the clipboard; enabled only once there is
	 *  a real directory to copy (see update_output_card()), unlike
	 *  _output_change which stays enabled with no film at all. */
	SlangFlatButton* _output_copy_path = nullptr;

	SlangCard* _audio_card = nullptr;
	SlangAudioPipelineView* _pipeline = nullptr;
	/** The Sound card's Centre mix choice: a segmented control of three flat
	 *  buttons (Off / Soft / Hard == 0/30/45 degrees) whose selected member
	 *  is PRIMARY.  The state lives in Config::Slang::mix_angle_deg -- there
	 *  is deliberately no cached member to go stale; update_mix_angle() reads
	 *  the config every time. */
	SlangFlatButton* _mix_off = nullptr;
	SlangFlatButton* _mix_soft = nullptr;
	SlangFlatButton* _mix_hard = nullptr;
	SlangFlatButton* _audio_language = nullptr;
	SlangFlatButton* _audio_language_clear = nullptr;
	/** Shown only while no language is set: says what the essence will claim
	 *  anyway, since libdcp has no "unspecified" to write there. */
	wxStaticText* _audio_language_note = nullptr;

	SlangFlatButton* _settings = nullptr;
	SlangFlatButton* _new = nullptr;

	SlangFlatButton* _create = nullptr;
	wxStaticText* _create_note = nullptr;
	/** Beside the note, shown only once THIS screen's export finished OK: the
	 *  answer to "where did it go?", which the screen otherwise never gives. */
	SlangFlatButton* _open_folder = nullptr;
	/** The export this screen queued (JobManager owns it), and whether it
	 *  finished successfully.  Weak, because the host may clear finished jobs. */
	std::weak_ptr<Job> _export_job;
	bool _export_done = false;
	/** True when that export finished in error (or was cancelled): the footer
	 *  must not go back to "Everything is ready." as if nothing had happened. */
	bool _export_failed = false;
	/** Shown only while there is at least one job worth reporting. */
	SlangCard* _progress_card = nullptr;
	/** True once the export has scrolled the column down to the Progress card;
	 *  cleared when the export ends, so the next one scrolls again. */
	bool _progress_scrolled = false;

	/** The footer's two margins, kept in step with the scroller's by resized()
	 *  so the action row lands on the same column as the cards it acts on. */
	wxSizerItem* _footer_left = nullptr;
	wxSizerItem* _footer_right = nullptr;

	JobManagerView* _jobs = nullptr;

	std::weak_ptr<SlangAudioAnalyseJob> _analysis_job;
	wxTimer _analysis_timer;
	/** subtitle content added here that still needs its "use" default applied
	 *  once the examine job has filled in its text tracks */
	std::vector<std::weak_ptr<Content>> _pending_subtitles;

	boost::signals2::scoped_connection _film_changed_connection;
	boost::signals2::scoped_connection _film_content_changed_connection;
	boost::signals2::scoped_connection _job_added_connection;
	boost::signals2::scoped_connection _jobs_changed_connection;
	boost::signals2::scoped_connection _analysis_finished_connection;
};


#endif

#endif
