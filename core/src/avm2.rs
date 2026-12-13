//! ActionScript Virtual Machine 2 (AS3) support

use crate::avm2::bytearray::ObjectEncoding;
use crate::avm2::class::{AllocatorFn, CustomConstructorFn};
use crate::avm2::e4x::XmlSettings;
use crate::avm2::error::{
    Error1014Type, make_error_1014, make_error_1027, make_error_1047, make_error_1107,
    make_error_2022, make_error_2023,
};
use crate::avm2::function::exec;
use crate::avm2::globals::{
    SystemClassDefs, SystemClasses, init_builtin_system_class_defs, init_builtin_system_classes,
    init_native_system_classes,
};
use crate::avm2::method::{Method, NativeMethodImpl};
use crate::avm2::object::{FunctionObject, WorkerObject};
use crate::avm2::scope::ScopeChain;
use crate::avm2::script::{Script, TranslationUnit};
use crate::avm2::stack::Stack;
use crate::character::Character;
use crate::context::UpdateContext;
use crate::display_object::{DisplayObject, MovieClip, TDisplayObject};
use crate::string::{AvmString, StringContext};
use crate::tag_utils::SwfMovie;
use crate::{PlayerMode, PlayerRuntime};

use fnv::FnvHashMap;
use gc_arena::lock::GcRefLock;
use gc_arena::{Collect, Gc, Mutation};
use ruffle_wstr::WStr;
use swf::DoAbc2Flag;
use swf::avm2::read::Reader;
use swf::error::AbcParseError;

pub mod activation;
mod amf;
pub mod api_version;
mod array;
pub mod bytearray;
mod call_stack;
mod class;
mod domain;
pub(crate) mod dynamic_map;
mod e4x;
pub mod error;
pub mod error_messages;
pub(crate) mod events;
mod filters;
mod flv;
mod function;
pub mod globals;
mod index;
mod metadata;
mod method;
mod multiname;
mod namespace;
pub mod object;
mod op;
mod optimizer;
mod parameters;
pub mod property;
mod property_map;
mod qname;
mod regexp;
pub(crate) mod scope;
pub mod script;
#[cfg(feature = "known_stubs")]
pub mod specification;
mod stack;
mod stubs;
mod traits;
mod value;
pub mod vector;
mod verify;
mod vtable;

pub use crate::avm2::activation::Activation;
pub use crate::avm2::array::ArrayStorage;
pub use crate::avm2::call_stack::CallStack;
pub use crate::avm2::class::Class;
#[allow(unused)] // For debug_ui
pub use crate::avm2::domain::{Domain, DomainPtr};
pub use crate::avm2::error::Error;
pub use crate::avm2::flv::FlvValueAvm2Ext;
pub use crate::avm2::function::FunctionArgs;
pub use crate::avm2::globals::flash::ui::context_menu::make_context_menu_state;
pub use crate::avm2::multiname::Multiname;
pub use crate::avm2::namespace::{CommonNamespaces, Namespace};
pub use crate::avm2::object::{
    ArrayObject, BitmapDataObject, ClassObject, EventObject, LoaderInfoObject, Object,
    SharedObjectObject, SoundChannelObject, Stage3DObject, StageObject, TObject,
};
pub use crate::avm2::qname::QName;
pub use crate::avm2::value::Value;

use self::api_version::ApiVersion;
use self::object::WeakObject;
use self::scope::Scope;

const BROADCAST_WHITELIST: [&[u8]; 4] =
    [b"enterFrame", b"exitFrame", b"frameConstructed", b"render"];

/// The state of an AVM2 interpreter.
#[derive(Collect)]
#[collect(no_drop)]
pub struct Avm2<'gc> {
    /// The Flash Player version we're emulating.
    player_version: u8,

    /// The player runtime we're emulating
    #[collect(require_static)]
    pub player_runtime: PlayerRuntime,

    /// Values currently present on the operand stack.
    stack: Stack<'gc>,

    /// Scopes currently present of the scope stack.
    scope_stack: Vec<Scope<'gc>>,

    /// The current call stack of the player.
    call_stack: GcRefLock<'gc, CallStack<'gc>>,

    /// This domain is used exclusively for classes from playerglobals
    playerglobals_domain: Domain<'gc>,

    /// The domain associated with 'stage.loaderInfo.applicationDomain'.
    /// Note that this is a parent of the root movie clip's domain
    /// (which can be observed from ActionScript)
    stage_domain: Domain<'gc>,

    /// System classes.
    system_classes: Option<SystemClasses<'gc>>,

    /// System class definitions.
    system_class_defs: Option<SystemClassDefs<'gc>>,

    /// Top-level global object. It contains most top-level types (Object, Class) and functions.
    /// However, it's not strictly defined which items end up there.
    toplevel_global_object: Option<Object<'gc>>,

    /// The `Worker` whose runtime this `Avm2` instance represents — what
    /// `Worker.current` returns from any AS3 code executed by this `Avm2`.
    /// For the main `Avm2` this is the primordial worker; for an `Avm2`
    /// owned by a background worker thread it will be that worker.
    /// Populated during AVM2 initialization, once system classes are loaded,
    /// and remains set for the rest of the worker's lifetime.
    current_worker: Option<WorkerObject<'gc>>,

    /// Workers with a state change whose `workerState` event hasn't been
    /// dispatched yet.
    pub pending_worker_updates: Vec<WorkerObject<'gc>>,

    /// Pre-created known namespaces.
    namespaces: Gc<'gc, CommonNamespaces<'gc>>,

    #[collect(require_static)]
    native_method_table: &'static [Option<NativeMethodImpl>],

    #[collect(require_static)]
    native_instance_allocator_table: &'static [Option<AllocatorFn>],

    #[collect(require_static)]
    native_call_handler_table: &'static [Option<NativeMethodImpl>],

    #[collect(require_static)]
    native_custom_constructor_table: &'static [Option<CustomConstructorFn>],

    native_fast_call_list: &'static [usize],

    /// A list of objects which are capable of receiving broadcasts.
    ///
    /// Certain types of events are "broadcast events" that are emitted on all
    /// constructed objects in order of their creation, whether or not they are
    /// currently present on the display list. This list keeps track of that.
    broadcast_list: FnvHashMap<AvmString<'gc>, Vec<WeakObject<'gc>>>,

    alias_to_class_map: FnvHashMap<AvmString<'gc>, ClassObject<'gc>>,
    class_to_alias_map: FnvHashMap<Class<'gc>, AvmString<'gc>>,

    #[collect(require_static)]
    pub xml_settings: XmlSettings,

    pub default_bytearray_encoding: ObjectEncoding,

    /// The api version of our root movie clip. Note - this is used as the
    /// api version for swfs loaded via `Loader`, overriding the api version
    /// specified in the loaded SWF. This is only used for API versioning (hiding
    /// definitions from playerglobals) - version-specific behavior in things like
    /// `gotoAndPlay` uses the current movie clip's SWF version.
    #[collect(require_static)]
    pub root_api_version: ApiVersion,

    #[collect(require_static)]
    pub optimizer_settings: OptimizerSettings,
}

impl<'gc> Avm2<'gc> {
    /// Construct a new AVM interpreter.
    pub fn new(
        context: &mut StringContext<'gc>,
        player_version: u8,
        player_runtime: PlayerRuntime,
    ) -> Self {
        let mc = context.gc();

        let playerglobals_domain = Domain::uninitialized_domain(mc, None);
        let stage_domain = Domain::uninitialized_domain(mc, Some(playerglobals_domain));

        let namespaces = CommonNamespaces::new(context);

        Self {
            player_version,
            player_runtime,
            stack: Stack::new(mc),
            scope_stack: Vec::new(),
            call_stack: GcRefLock::new(mc, CallStack::new().into()),
            playerglobals_domain,
            stage_domain,
            system_classes: None,
            system_class_defs: None,
            toplevel_global_object: None,
            current_worker: None,
            pending_worker_updates: Vec::new(),

            namespaces: Gc::new(mc, namespaces),

            native_method_table: Default::default(),
            native_instance_allocator_table: Default::default(),
            native_call_handler_table: Default::default(),
            native_custom_constructor_table: Default::default(),
            native_fast_call_list: Default::default(),
            broadcast_list: Default::default(),

            alias_to_class_map: Default::default(),
            class_to_alias_map: Default::default(),

            xml_settings: XmlSettings::new_default(),
            default_bytearray_encoding: ObjectEncoding::Amf3,

            // Set the lowest version for now - this will be overridden when we set our movie
            root_api_version: ApiVersion::AllVersions,

            optimizer_settings: OptimizerSettings::enable_all(),
        }
    }

    pub fn load_player_globals(context: &mut UpdateContext<'gc>) {
        let globals = context.avm2.playerglobals_domain;
        globals::load_playerglobal(context, globals);
    }

    pub fn playerglobals_domain(&self) -> Domain<'gc> {
        self.playerglobals_domain
    }

    pub(crate) fn debug_scope_stack(&self) -> &[Scope<'gc>] {
        &self.scope_stack
    }

    pub(crate) fn debug_call_stack_is_empty(&self) -> bool {
        self.call_stack.borrow().is_empty()
    }

    pub(crate) fn debug_current_worker(&self) -> Option<WorkerObject<'gc>> {
        self.current_worker
    }

    pub(crate) fn debug_alias_to_class_map(&self) -> &FnvHashMap<AvmString<'gc>, ClassObject<'gc>> {
        &self.alias_to_class_map
    }

    pub(crate) fn debug_clear_misc(&mut self) {
        self.broadcast_list.clear();
        self.scope_stack.clear();
        self.alias_to_class_map.clear();
        self.class_to_alias_map.clear();
        self.current_worker = None;
        self.pending_worker_updates.clear();
    }

    pub(crate) fn debug_clear_toplevel_global(&mut self) {
        self.toplevel_global_object = None;
    }

    pub(crate) fn debug_clear_stage_domain(&mut self, mc: &Mutation<'gc>) {
        self.stage_domain.debug_clear_in_place(mc);
        self.stage_domain = Domain::uninitialized_domain(mc, None);
    }

    pub(crate) fn debug_clear_playerglobals_domain(&mut self, mc: &Mutation<'gc>) {
        self.playerglobals_domain.debug_clear_in_place(mc);
        self.playerglobals_domain = Domain::uninitialized_domain(mc, None);
    }

    pub(crate) fn debug_generic_vector_app_summary(&self) -> String {
        let mut co_names = self
            .system_classes
            .as_ref()
            .map(|sc| sc.generic_vector.debug_application_names())
            .unwrap_or_default();
        co_names.sort();
        let mut cls_names = self
            .system_class_defs
            .as_ref()
            .map(|sc| sc.generic_vector.debug_application_names())
            .unwrap_or_default();
        cls_names.sort();
        format!(
            "generic_vector co_apps={} [{}] | class_apps={} [{}]",
            co_names.len(),
            co_names
                .iter()
                .take(25)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
            cls_names.len(),
            cls_names
                .iter()
                .take(25)
                .cloned()
                .collect::<Vec<_>>()
                .join(", "),
        )
    }

    pub(crate) fn debug_clear_generic_vector_applications(&mut self, mc: &Mutation<'gc>) {
        if let Some(sc) = &self.system_classes {
            sc.generic_vector.debug_clear_applications(mc);
        }
        if let Some(sc) = &self.system_class_defs {
            sc.generic_vector.debug_clear_applications(mc);
        }
    }

    pub(crate) fn debug_all_generic_vector_app_names(&self) -> Vec<String> {
        let mut names = std::collections::BTreeSet::new();
        if let Some(sc) = &self.system_classes {
            names.extend(sc.generic_vector.debug_application_names());
        }
        if let Some(sc) = &self.system_class_defs {
            names.extend(sc.generic_vector.debug_application_names());
        }
        names.into_iter().collect()
    }

    pub(crate) fn debug_remove_generic_vector_app_by_name(
        &mut self,
        mc: &Mutation<'gc>,
        name: &str,
    ) {
        if let Some(sc) = &self.system_classes {
            sc.generic_vector.debug_remove_application_by_name(mc, name);
        }
        if let Some(sc) = &self.system_class_defs {
            sc.generic_vector.debug_remove_application_by_name(mc, name);
        }
    }

    pub(crate) fn debug_clear_system_classes_only(&mut self) {
        self.system_classes = None;
    }

    pub(crate) fn debug_clear_system_class_defs_only(&mut self) {
        self.system_class_defs = None;
    }

    /// Return the current set of system classes.
    ///
    /// This function panics if the interpreter has not yet been initialized.
    pub fn classes(&self) -> &SystemClasses<'gc> {
        self.system_classes.as_ref().unwrap()
    }

    /// Return the current set of system class definitions.
    ///
    /// This function panics if the interpreter has not yet been initialized.
    pub fn class_defs(&self) -> &SystemClassDefs<'gc> {
        self.system_class_defs.as_ref().unwrap()
    }

    pub fn toplevel_global_object(&self) -> Option<Object<'gc>> {
        self.toplevel_global_object
    }

    /// Returns the `Worker` whose runtime this `Avm2` instance represents.
    /// For the main `Avm2` this is the primordial worker; for an `Avm2`
    /// owned by a background worker thread this is that worker.
    ///
    /// Panics if called before AVM2 initialization is complete.
    pub fn current_worker(&self) -> WorkerObject<'gc> {
        self.current_worker
            .expect("current worker should be initialized before any AVM2 code runs")
    }

    pub fn register_class_alias(&mut self, name: AvmString<'gc>, class_object: ClassObject<'gc>) {
        self.alias_to_class_map.insert(name, class_object);
        self.class_to_alias_map
            .insert(class_object.inner_class_definition(), name);
    }

    pub fn get_class_by_alias(&self, name: AvmString<'gc>) -> Option<ClassObject<'gc>> {
        self.alias_to_class_map.get(&name).copied()
    }

    pub fn get_alias_by_class(&self, cls: Class<'gc>) -> Option<AvmString<'gc>> {
        self.class_to_alias_map.get(&cls).copied()
    }

    /// Run a script's initializer method.
    #[inline(never)]
    pub fn run_script_initializer(
        script: Script<'gc>,
        context: &mut UpdateContext<'gc>,
    ) -> Result<(), Error<'gc>> {
        let (method, global_object, domain) = script.init();

        let scope = ScopeChain::new(domain);
        // Script `global` classes extend Object
        let bound_superclass = Some(context.avm2.classes().object);

        // Provide a callee object if necessary
        let callee = if method.needs_arguments_object() {
            Some(FunctionObject::from_method(
                context,
                method,
                scope,
                Some(global_object.into()),
                bound_superclass,
            ))
        } else {
            None
        };

        // TODO can we skip creating this temporary Activation?
        let mut activation = Activation::from_nothing(context);

        exec(
            method,
            scope,
            global_object.into(),
            bound_superclass,
            FunctionArgs::empty(),
            &mut activation,
            callee,
        )?;

        Ok(())
    }

    /// Dispatch an event on an object.
    ///
    /// This will become its own self-contained activation and swallow
    /// any resulting error (after logging).
    ///
    /// Attempts to dispatch a non-event object will panic.
    ///
    /// Returns `true` if the event has been handled.
    pub fn dispatch_event(
        context: &mut UpdateContext<'gc>,
        event: EventObject<'gc>,
        target: Object<'gc>,
    ) -> bool {
        Self::dispatch_event_internal(context, event, target, false)
    }

    /// Simulate dispatching an event.
    ///
    /// This method is similar to [`Self::dispatch_event`],
    /// but it does not execute event handlers.
    ///
    /// Returns `true` when the event would have been handled if not simulated.
    pub fn simulate_event_dispatch(
        context: &mut UpdateContext<'gc>,
        event: EventObject<'gc>,
        target: Object<'gc>,
    ) -> bool {
        Self::dispatch_event_internal(context, event, target, true)
    }

    fn dispatch_event_internal(
        context: &mut UpdateContext<'gc>,
        event: EventObject<'gc>,
        target: Object<'gc>,
        simulate_dispatch: bool,
    ) -> bool {
        let mut activation = Activation::from_nothing(context);

        events::dispatch_event(&mut activation, target, event, simulate_dispatch)
    }

    /// Add an object to the broadcast list.
    ///
    /// Each broadcastable event contains its own broadcast list. You must
    /// register all objects that have event handlers with that event's
    /// broadcast list by calling this function. Attempting to register a
    /// broadcast listener for a non-broadcast event will do nothing.
    ///
    /// Attempts to register the same listener for the same event will also do
    /// nothing.
    pub fn register_broadcast_listener(
        context: &mut UpdateContext<'gc>,
        object: Object<'gc>,
        event_name: AvmString<'gc>,
    ) {
        if !BROADCAST_WHITELIST.iter().any(|x| *x == &event_name) {
            return;
        }

        let bucket = context.avm2.broadcast_list.entry(event_name).or_default();

        for entry in bucket.iter() {
            // Note: comparing pointers is correct because GcWeak keeps its allocation alive,
            // so the pointers can't overlap by accident.
            if std::ptr::eq(entry.as_ptr(), object.as_ptr()) {
                return;
            }
        }

        bucket.push(object.downgrade());
    }

    /// Applies pending worker state changes and dispatches their
    /// `workerState` events. Workers queued by those event handlers are left
    /// for the next call.
    pub fn update_pending_workers(context: &mut UpdateContext<'gc>) {
        for worker in std::mem::take(&mut context.avm2.pending_worker_updates) {
            worker.update_state(context);
        }
    }

    fn has_broadcast_listener(object: Object<'gc>, event_name: AvmString<'gc>) -> bool {
        object
            .get_slot(crate::avm2::globals::slots::flash_events_event_dispatcher::DISPATCH_LIST)
            .as_object()
            .and_then(|o| o.as_dispatch_object())
            .is_some_and(|d| d.dispatch().has_event_listener(event_name))
    }

    /// Prunes dead weak references and objects with no remaining listeners from all
    /// broadcast event lists.
    pub fn prune_broadcast_listeners(&mut self, mc: &Mutation<'gc>) {
        for (&event_name, bucket) in &mut self.broadcast_list {
            bucket.retain(|x| {
                x.upgrade(mc)
                    .is_some_and(|obj| Self::has_broadcast_listener(obj, event_name))
            });
        }
    }

    /// Returns `true` if `broadcast_list` currently has any registered listeners for `event_name`.
    #[inline]
    pub fn has_broadcast_listeners(&self, event_name: &[u8]) -> bool {
        self.broadcast_list
            .get(WStr::from_units(event_name))
            .is_some_and(|list| !list.is_empty())
    }

    pub fn broadcast_listener_count(&self) -> usize {
        self.broadcast_list.values().map(Vec::len).sum()
    }

    pub(crate) fn iter_broadcast_lists(
        &self,
    ) -> impl Iterator<Item = (AvmString<'gc>, &[WeakObject<'gc>])> {
        self.broadcast_list
            .iter()
            .map(|(&event, bucket)| (event, bucket.as_slice()))
    }

    /// Dispatch an event on all objects in the current execution list.
    ///
    /// `on_type` specifies a class or interface constructor whose instances,
    /// implementers, and/or subclasses define the set of objects that will
    /// receive the event. You can broadcast to just display objects, or
    /// specific interfaces, and so on.
    ///
    /// Attempts to broadcast a non-broadcast event will do nothing. To add a
    /// new broadcast type, you must add it to the `BROADCAST_WHITELIST` first.
    ///
    /// Attempts to broadcast a non-event object will panic.
    pub fn broadcast_event(
        context: &mut UpdateContext<'gc>,
        event: EventObject<'gc>,
        on_type: ClassObject<'gc>,
    ) {
        let event_name = event.event().event_type();

        if !BROADCAST_WHITELIST.iter().any(|x| *x == &event_name) {
            return;
        }

        let el_length = context
            .avm2
            .broadcast_list
            .entry(event_name)
            .or_default()
            .len();

        for i in 0..el_length {
            let object = context
                .avm2
                .broadcast_list
                .get(&event_name)
                .unwrap()
                .get(i)
                .copied();

            if let Some(object) = object.and_then(|obj| obj.upgrade(context.gc()))
                && object.is_of_type(on_type.inner_class_definition())
                && Self::has_broadcast_listener(object, event_name)
            {
                let mut activation = Activation::from_nothing(context);

                events::broadcast_event(&mut activation, object, event);
            }
        }
        // Once we're done iterating, remove dead weak references and objects that no longer
        // have any listeners for this broadcast event.
        context
            .avm2
            .broadcast_list
            .entry(event_name)
            .or_default()
            .retain(|x| {
                x.upgrade(context.gc_context)
                    .is_some_and(|obj| Self::has_broadcast_listener(obj, event_name))
            });
    }

    pub fn lookup_class_for_character(
        activation: &mut Activation<'_, 'gc>,
        movie_clip: MovieClip<'gc>,
        domain: Domain<'gc>,
        name: AvmString<'gc>,
        id: u16,
    ) -> Result<ClassObject<'gc>, Error<'gc>> {
        let movie = movie_clip.movie();

        let class_object = domain
            .get_defined_value_handling_vector(activation, name)?
            .as_object()
            .and_then(|o| o.as_class_object())
            .ok_or_else(|| make_error_1014(activation, Error1014Type::ReferenceError, name))?;

        let class = class_object.inner_class_definition();

        let library = activation.context.library.library_for_movie_mut(movie);
        let character = library.character_by_id(id);

        if let Some(character) = character {
            if matches!(
                character,
                Character::EditText(_)
                    | Character::Graphic(_)
                    | Character::MovieClip(_)
                    | Character::Avm2Button(_)
            ) {
                // The class must extend DisplayObject to ensure that events
                // can properly be dispatched to them
                if !class.has_class_in_chain(activation.avm2().class_defs().display_object) {
                    return Err(make_error_2022(activation, class));
                }
            }
        } else if movie_clip.avm2_class().is_none() {
            // If this ID doesn't correspond to any character, and the MC that
            // we're processing doesn't have an AVM2 class set, then this
            // ClassObject is going to be the class of the MC. Ensure it
            // subclasses Sprite.
            if !class.has_class_in_chain(activation.avm2().class_defs().sprite) {
                return Err(make_error_2023(activation, class));
            }
        }

        Ok(class_object)
    }

    /// Load an ABC file embedded in a `DoAbc` or `DoAbc2` tag.
    pub fn do_abc(
        context: &mut UpdateContext<'gc>,
        data: &[u8],
        name: Option<AvmString<'gc>>,
        flags: DoAbc2Flag,
        domain: Domain<'gc>,
        movie: SwfMovie<'gc>,
    ) -> Result<Option<Script<'gc>>, Error<'gc>> {
        let abc = if let Some(cached) = movie.cached_abc(data) {
            cached
        } else {
            let mut reader = Reader::new(data);
            let parsed = match reader.read() {
                Ok(abc) => std::sync::Arc::new(abc),
                Err(AbcParseError::MethodInfoOutOfBounds {
                    method_count,
                    method_index,
                }) => {
                    let mut activation = Activation::from_nothing(context);
                    return Err(make_error_1027(&mut activation, method_index, method_count));
                }
                Err(_) => {
                    let mut activation = Activation::from_nothing(context);
                    return Err(make_error_1107(&mut activation));
                }
            };
            movie.cache_abc(data, &parsed);
            parsed
        };

        let mut activation = Activation::from_domain(context, domain);
        // Make sure we have the correct domain for code that tries to access it
        // using `activation.domain()`
        activation.set_outer(ScopeChain::new(domain));

        if abc.scripts.is_empty() {
            return Err(make_error_1047(&mut activation));
        }

        let num_scripts = abc.scripts.len();
        let tunit = TranslationUnit::from_abc(abc, domain, name, movie, activation.gc());
        tunit.load_classes(&mut activation)?;
        for i in 0..num_scripts {
            tunit.load_script(i as u32, &mut activation)?;
        }

        if !flags.contains(DoAbc2Flag::LAZY_INITIALIZE) {
            return Ok(Some(tunit.get_script(num_scripts - 1).unwrap()));
        }
        Ok(None)
    }

    /// Load the playerglobal ABC file.
    pub fn load_builtin_abc(
        context: &mut UpdateContext<'gc>,
        data: &[u8],
        domain: Domain<'gc>,
        movie: SwfMovie<'gc>,
    ) {
        let mut reader = Reader::new(data);
        let Ok(abc) = reader.read() else {
            panic!("Builtin ABC should be valid");
        };

        let mut activation = Activation::from_domain(context, domain);
        // Make sure we have the correct domain for code that tries to access its
        // domain using `activation.domain()`
        activation.set_outer(ScopeChain::new(domain));

        let tunit = TranslationUnit::from_abc(
            std::sync::Arc::new(abc),
            domain,
            None,
            movie,
            activation.gc(),
        );

        globals::init_early_classes(&mut activation, tunit).expect("Early classes should load");

        // At this point we have everything necessary to load scripts and classes.

        tunit
            .load_classes(&mut activation)
            .expect("Classes should load");

        // These Classes are absolutely critical to the runtime, so make sure
        // we've registered them before anything else.
        init_builtin_system_class_defs(&mut activation);

        // The second script (script #1) is Toplevel.as, and includes important
        // builtin classes such as Namespace, QName, and XML.
        let toplevel_script = tunit
            .load_script(1, &mut activation)
            .expect("Script should load");

        // We intentionally avoid running the script initializer here
        let (_, toplevel_global, _) = toplevel_script.init();

        activation.avm2().toplevel_global_object = Some(toplevel_global);

        // HACK: Replace ScopeChains on the class vtable of `Object` to include
        // the toplevel global.
        let mc = activation.gc();

        let new_scope = ScopeChain::new(tunit.domain());
        let new_scope = new_scope.chain(mc, &[Scope::new(toplevel_global.into())]);

        activation
            .avm2()
            .classes()
            .object
            .vtable()
            .replace_scopes_with(mc, new_scope);

        // The scopes must be correct before we run the script initializer from
        // `init_builtin_system_classes`.
        init_builtin_system_classes(&mut activation);

        // The first script (script #0) is globals.as, and includes other builtin
        // classes that are less critical for the AVM to load.
        tunit
            .load_script(0, &mut activation)
            .expect("Script should load");
        init_native_system_classes(&mut activation);
    }

    pub fn stage_domain(&self) -> Domain<'gc> {
        self.stage_domain
    }

    /// Pushes an executable on the call stack
    pub fn push_call(&self, mc: &Mutation<'gc>, method: Method<'gc>) {
        self.call_stack.borrow_mut(mc).push(method)
    }

    /// Pops an executable off the call stack
    pub fn pop_call(&self, mc: &Mutation<'gc>) {
        self.call_stack.borrow_mut(mc).pop();
    }

    pub fn call_stack(&self) -> GcRefLock<'gc, CallStack<'gc>> {
        self.call_stack
    }

    pub fn capture_call_stack(&self) -> CallStack<'gc> {
        self.call_stack.borrow().capture()
    }

    fn push_scope(&mut self, scope: Scope<'gc>) {
        self.scope_stack.push(scope);
    }

    fn pop_scope(&mut self) {
        self.scope_stack.pop();
    }

    /// Gets the public namespace, versioned based on the current root SWF.
    /// See `AvmCore::findPublicNamespace()`
    /// https://github.com/adobe/avmplus/blob/858d034a3bd3a54d9b70909386435cf4aec81d21/core/AvmCore.cpp#L5809C25-L5809C25
    pub fn find_public_namespace(&self) -> Namespace<'gc> {
        self.namespaces.public_for(self.root_api_version)
    }

    pub fn optimizer_settings(&self) -> OptimizerSettings {
        self.optimizer_settings
    }

    pub fn set_optimizer_settings(&mut self, settings: OptimizerSettings) {
        self.optimizer_settings = settings;
    }

    // Report an uncaught AVM2 error.
    // TODO should the `display_object` parameter be optional or not?
    #[cold]
    #[inline(never)]
    pub fn uncaught_error(
        activation: &mut Activation<'_, 'gc>,
        _display_object: Option<DisplayObject<'gc>>,
        error: Error<'gc>,
        extra_info: &str,
    ) {
        // Flash Player traces uncaught errors, but when trace is disabled
        // (e.g. release mode), FP doesn't stringify the error for the second
        // time, which is observable.
        if activation.context.player_mode == PlayerMode::Debug {
            let stringified = error.to_string(activation);
            activation.context.avm_trace(&stringified);
        }

        // This will print the properly formatted error
        let stringified = error.to_string(activation);
        tracing::error!("{}: {}", extra_info, stringified);

        // TODO: push the error onto `loaderInfo.uncaughtErrorEvents`
    }
}

#[derive(Clone, Copy)]
pub struct OptimizerSettings {
    pub early_binding_enabled: bool,
    pub dse_enabled: bool,
}

impl OptimizerSettings {
    pub fn enable_all() -> Self {
        OptimizerSettings {
            early_binding_enabled: true,
            dse_enabled: true,
        }
    }
}

pub trait Avm2StrRepresentable: Sized {
    fn from_avm2_str(s: &WStr) -> Option<Self>;

    fn as_avm2_str<'gc>(
        &self,
        context: &impl crate::string::HasStringContext<'gc>,
    ) -> AvmString<'gc>;
}
