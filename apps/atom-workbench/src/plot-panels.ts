// The data plots (ui-design.md §6.16, §6.20): the lab desktop's plot panels, drawn by its plot engine inside this
// program (desktop-native/src/plots.rs). The page commits a result's Datasets (plot-data.ts) to the program's
// Runtime and says which panels stand on the board; the board and its cards are the desktop's own code
// (apps/desktop/ui/src/views/board.ts) over the desktop's own transport, so a panel's Setting, its pointer readout
// and its pictures are the experiment windows'. Nothing here draws.
import {Transport} from '../../desktop/ui/src/transport.js';
import {PanelBoard} from '../../desktop/ui/src/views/board.js';
import {SaveFigure} from '../../desktop/ui/src/views/save_figure.js';
import {Dialog} from '../../desktop/ui/src/fluent/index.js';
import type {PlotDataset,PlotEvent,PlotSignal} from './plot-data.js';
import type {Panel} from '../../desktop/ui/src/protocol.js';

/** A panel on the board: its name (the card's), the signal it shows, its engine size preset, its title (in the picture)
 * and the unit its time axis is shown in (the title and the unit are the Display settings' start; the operator's own
 * change in Setting stands after it). `x`: the Point axis drawn along x, for a signal that is not among the result's
 * Datasets (a scan's). */
export interface PlotPanel {id:string;signal:string;size:string;title?:string;xUnit?:string;x?:string}
/** A panel's region as it changed (zlc-plot service.rs `selections`): the panel, the signal it was drawn on and the
 * region in the plot's words (its selection document: `plot_kind`, `selector_kind`, `ranges` of `{axis, lower,
 * upper}`), null when it went. */
export interface PlotSelection {panel:string;signal:string;selection:{plot_kind:string;selector_kind:string;ranges:{axis:string;lower:number;upper:number}[]}|null}

/** The run every result's Datasets are committed under: a new result replaces the last. */
const OWNER='atom';
/** The run a scan's points are committed under, one event a signal a point: a new scan replaces the last. */
const SCAN_OWNER='atom-scan';

export class Plots {
  private readonly transport=new Transport(1);
  // The page places the panels and gives each its result: none is removed, none has a Signal or a Window to choose.
  private readonly board=new PanelBoard(this.transport,'plot-panels',{placesPanels:true});
  /** What the plots could not do, in the engine's words: above the board, gone with the next command that is done. */
  private readonly refusal=document.createElement('p');
  /** The plots' node: the host puts it where the plots stand. */
  readonly root=document.createElement('div');
  /** The panels the page's view asked for: what each was placed with -- its signal, its title and its time unit. Which
   * panels stand is the page's alone (the board's host places them: a card has no × and no Remove). */
  private placed=new Map<string,{signal:string;title?:string;xUnit?:string}>();
  /** The Datasets last committed, as sent. */
  private committed='';
  /** The panels whose card holds its picture's room: the engine told its picture or the size it will be drawn at.
   * Until every panel placed does, the plots stand unseen: a card that waits for its first picture is its title
   * strip alone, and it would come at that height and then grow. (A panel just placed on a scan's signals is first
   * told "no source read" -- an error -- and its size a moment later: an error is no room.) */
  private readonly roomy=new Set<string>();
  /** Whether the plots stand as they will be seen: every panel placed holds its room and the board has laid the
   * cards out, or the engine's refusal is to be read. Until then they stand unseen at no height; what their place
   * keeps meanwhile is its host's (app.ts `plotPlace`). */
  ready=true;
  /** Told each time `ready` changes. */
  readyChanged:()=>void=()=>{};
  /** Told each region drawn, moved or removed on a panel (the scan page narrows its plan by one). */
  selected:(selections:readonly PlotSelection[])=>void=()=>{};

  constructor(){
    this.root.className='plot-panels';this.refusal.className='note error wrap';this.refusal.setAttribute('role','alert');this.refusal.hidden=true;
    this.root.append(this.refusal,this.board.root);
    this.board.onSave=panel=>void this.save(panel);
    // Moved to a page shown (or that page shown again), the board can lay the cards out there.
    new ResizeObserver(()=>this.measured()).observe(this.root);
    this.transport.attach({
      state:state=>{this.board.accept(state);this.measured(state.panels);const selections=(state as {selections?:PlotSelection[]}).selections;if(selections)this.selected(selections);},
      frame:frame=>this.board.frame(frame),image:(frame,image)=>this.board.image(frame,image),
      shared:event=>this.board.shared(event),releaseMappings:mapping=>this.board.releaseMappings(mapping),
      changed:()=>{const words=this.transport.lastError;if(this.refusal.textContent!==words)this.refusal.textContent=words;this.refusal.hidden=!words;this.measured();},
    });
    // The pictures are drawn at the device ratio the desktop's are (scale.ts), shown 1:1.
    if(this.transport.connected)this.transport.send({action:'ready',dpr:Number(document.documentElement.dataset.qtDpr)||devicePixelRatio});
  }
  /** Whether this page can reach the program's plots (its window, or a served page's plot service). */
  get connected():boolean{return this.transport.connected;}
  /** The panels' state as the engine told it: which cards hold their room now. The plots are ready once all placed
   * do and the board has laid them out -- now, by its own layout (board.ts `layout`), not at its next frame
   * (`schedule`), so they are seen at their height at once; a board that cannot lay out yet (its page not shown)
   * is laid out when it can (the root's size changes). Once ready they stay so until a panel placed waits again:
   * a card carried, which the board does not lay out meanwhile, is no waiting. */
  private measured(panels?:readonly Panel[]):void{
    // A state may still list a panel this page has closed (the engine's answer to an earlier command): it is not the
    // panel placed again later, which holds its room only once the engine says so of it.
    for(const panel of panels??[])if(this.placed.has(panel.id)&&(panel.frame||panel.display_size))this.roomy.add(panel.id);
    const waiting=this.refusal.hidden&&[...this.placed.keys()].some(id=>!this.roomy.has(id));
    const ready=!waiting&&(this.ready||!this.refusal.hidden||this.board.layout()!==null);
    this.root.classList.toggle('waiting',!ready);
    if(ready!==this.ready){this.ready=ready;this.readyChanged();}
  }

  /** Setting's Save figure…: the desktop's Save figure rows for `panel` -- its picture as shown and the archive of
   * its data, which the lab desktop's Figure Viewer opens. The folder starts as the program's (`figure_folder`). */
  private async save(panel:string):Promise<void>{
    const dialog=new Dialog('Save figure'),rows=new SaveFigure(this.transport,panel,false);
    const folder=await this.transport.request({action:'figure_folder'}).then(answer=>String((answer as {path?:string}|null)?.path??''),()=>'');
    rows.update(folder,panel,true);
    dialog.content.append(rows.rows);dialog.actions.append(rows.command.root);dialog.addAction('Close','close');
    await dialog.open();
  }

  /** The program's answer to a query of the page's own (desktop-native/src/scan.rs `scan_plan`). */
  ask(command:{action:string}&Record<string,unknown>):Promise<unknown>{return this.transport.request(command);}
  /** A scan's run: begun with its signals' declarations, a finished point's events committed, sealed when it ends. */
  scan(part:{begin?:readonly PlotSignal[];commit?:readonly PlotEvent[];seal?:true}):void{
    this.transport.send({action:'run',owner:SCAN_OWNER,...(part.begin?{begin:{record:{},signals:part.begin}}:{}),...(part.commit?{commit:part.commit}:{}),...(part.seal?{seal:{}}:{})});
  }

  /** A result's Datasets and the panels now on the board. Datasets that differ from the last committed are
   * committed: one run, begun with every signal's declaration, one event each, sealed; none (`undefined`: the
   * panels show a scan's signals) leaves the last result's as they are. Panels no longer shown leave, new ones are
   * placed, a panel shown another signal or time unit is told. */
  show(datasets:readonly PlotDataset[]|undefined,panels:readonly PlotPanel[]):void{
    for(const [id,old] of [...this.placed])if(!panels.some(panel=>panel.id===id)){this.transport.send({action:'close_panel',panel:id});this.placed.delete(id);this.roomy.delete(id);}
    if(datasets){
      const run={owner:OWNER,begin:{record:{},signals:datasets.map(data=>data.declaration)},commit:datasets.map(data=>data.event),seal:{}};
      const text=JSON.stringify(run);
      if(text!==this.committed){this.committed=text;this.transport.send({action:'run',...run});}
    }
    for(const panel of panels){
      const old=this.placed.get(panel.id),told=(title:boolean,unit:boolean)=>({...(title&&panel.title!==undefined?{title:panel.title}:{}),...(unit&&panel.xUnit!==undefined?{x_display_unit:panel.xUnit}:{})});
      const parameters=told(true,true);
      // What each axis is in the picture is said, not left to the engine's choice: the Point axis is x and
      // the curves are groups, whatever the Point axis's role and however many curves there are.
      const point=panel.x??datasets?.find(data=>data.declaration.signal===panel.signal)?.declaration.point[0]?.id;
      const semantic={kind:'curve',...(point===undefined?{}:{[`fate:point:${point}`]:'x'}),'fate:cell_data:curve':'group'};
      if(!old){this.roomy.delete(panel.id);this.transport.send({action:'add_panel',panel:panel.id,signal:panel.signal,kind:'curve',target:{semantic,parameters,size:panel.size}});}
      else{
        if(old.signal!==panel.signal)this.transport.send({action:'configure',panel:panel.id,binding:{signal:panel.signal}});
        const changed=told(old.title!==panel.title,old.xUnit!==panel.xUnit);
        if(Object.keys(changed).length)this.transport.send({action:'configure',panel:panel.id,parameters:changed});
      }
      this.placed.set(panel.id,{signal:panel.signal,...(panel.title===undefined?{}:{title:panel.title}),...(panel.xUnit===undefined?{}:{xUnit:panel.xUnit})});
    }
    this.measured();
  }
}
