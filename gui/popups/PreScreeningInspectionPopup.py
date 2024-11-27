#=========================================================================================
# Licence, Reference and Credits
#=========================================================================================
__copyright__ = "Copyright (C) CCPN project (https://www.ccpn.ac.uk) 2014 - 2024"
__credits__ = ("Ed Brooksbank, Morgan Hayward, Victoria A Higman, Luca Mureddu, Eliza Płoskoń",
               "Timothy J Ragan, Brian O Smith, Daniel Thompson",
               "Gary S Thompson & Geerten W Vuister")
__licence__ = ("CCPN licence. See https://ccpn.ac.uk/software/licensing/")
__reference__ = ("Skinner, S.P., Fogh, R.H., Boucher, W., Ragan, T.J., Mureddu, L.G., & Vuister, G.W.",
                 "CcpNmr AnalysisAssign: a flexible platform for integrated NMR analysis",
                 "J.Biomol.Nmr (2016), 66, 111-124, https://doi.org/10.1007/s10858-016-0060-y")
#=========================================================================================
# Last code modification
#=========================================================================================
__modifiedBy__ = "$modifiedBy: Ed Brooksbank $"
__dateModified__ = "$dateModified: 2024-11-26 10:32:56 +0000 (Tue, November 26, 2024) $"
__version__ = "$Revision: 3.2.11 $"
#=========================================================================================
# Created
#=========================================================================================
__author__ = "$Author: Luca Mureddu $"
__date__ = "$Date: 2017-04-07 10:28:42 +0000 (Fri, April 07, 2017) $"
#=========================================================================================
# Start of code
#=========================================================================================

from ccpn import core
import matplotlib.pyplot as plt
from PyQt5 import QtGui, QtWidgets, QtCore
from ccpn.ui.gui.popups.Dialog import CcpnDialogMainWidget
from ccpn.ui.gui.widgets.ButtonList import ButtonList
from ccpn.ui.gui.widgets.Label import Label
from ccpn.ui.gui.widgets.Icon import Icon
from ccpn.ui.gui.widgets.Button import Button
from ccpn.ui.gui.widgets.CheckBox import CheckBox
from ccpn.ui.gui.widgets.Frame import Frame
from ccpn.ui.gui.widgets.MessageDialog import showWarning, showInfo
from ccpn.ui.gui.widgets.PulldownListsForObjects import SpectrumGroupPulldown
import ccpn.ui.gui.widgets.CompoundWidgets as cw
from ccpn.AnalysisScreen.lib.experimentAnalysis.PreScreeningAnalysis import (_calculatePreScreeningReport,
                                                                             _calculateFinalScores,
                                                                             _getInspectionResultFigure)
import ccpn.AnalysisScreen.lib.experimentAnalysis.matching.MatchingVariables as mv
from matplotlib.backends.backend_pdf import PdfPages
from ccpn.util.Path import aPath, fetchDir, joinPath
from ccpn.ui.gui.widgets.FileDialog import ExcelFileDialog, PDFFileDialog
from ccpn.core.lib.Pid import Pid


ReferenceSpectrumGroup = 'Reference_SpectrumGroup'
ControlSpectrumGroup = 'Control_SpectrumGroup'
DisplacerSpectrumGroup = 'Displacer_SpectrumGroup'
TargetSpectrumGroup = 'Target_SpectrumGroup'
SGVarNames = [ReferenceSpectrumGroup, ControlSpectrumGroup, TargetSpectrumGroup]
XLSX = '.xlsx'
MINIMUMWIDTHS = (None, 200)


class PreScreeningInspectionPopup(CcpnDialogMainWidget):
    """
    PreScreeningInspectionPopup implementation
    """
    FIXEDWIDTH = False
    FIXEDHEIGHT = False

    title = 'Pre-Screening Inspection'

    def __init__(self, parent=None, mainWindow=None, title=title, **kwds):
        super().__init__(parent, setLayout=True, windowTitle=title,
                         minimumSize=None, **kwds)

        if mainWindow is None:  #This allows opening the popup for graphical tests
            self.project = None
            self.current = None
            self.mainWindow = mainWindow
            self._resultPlotPath = aPath('')
        else:
            self.mainWindow = mainWindow
            self.project = self.mainWindow.project
            self.moduleArea = self.mainWindow.moduleArea
            self.application = self.mainWindow.application
            self.generalPreferences = self.application.preferences.general
            self.colourScheme = self.generalPreferences.colourScheme
            self.current = self.application.current
            self._resultPlotPath = self.project.plotsPath

        self.resultDataFrame = None
        self.warningIcon = Icon('icons/applications-system')
        self.dangerIcon = Icon('icons/applications-system')
        self.okIcon = Icon('icons/applications-system')

        self._createWidgets()
        self.setDefaultButton(None)
        self.mainWidget.getLayout().setAlignment(QtCore.Qt.AlignTop)

    def _createWidgets(self):

        row = 0
        self.rsgp = SpectrumGroupPulldown(self.mainWidget, mainWindow=self.mainWindow, fixedWidths=MINIMUMWIDTHS,
                                          labelText=ReferenceSpectrumGroup, grid=(row, 0), gridSpan=(1, 2))
        row += 1
        self.csgp = SpectrumGroupPulldown(self.mainWidget, mainWindow=self.mainWindow, fixedWidths=MINIMUMWIDTHS,
                                          labelText=ControlSpectrumGroup, grid=(row, 0), gridSpan=(1, 2))
        row += 1
        self.tsgp = SpectrumGroupPulldown(self.mainWidget, mainWindow=self.mainWindow, fixedWidths=MINIMUMWIDTHS,
                                          labelText=TargetSpectrumGroup, grid=(row, 0), gridSpan=(1, 2))
        self._guessSelection(self.rsgp, ReferenceSpectrumGroup)
        self._guessSelection(self.csgp, ControlSpectrumGroup)
        self._guessSelection(self.tsgp, TargetSpectrumGroup)

        row += 1
        self.calculateLabel = Label(self.mainWidget, 'Start Inspection', grid=(row, 0))
        self.calculateButton = Button(self.mainWidget, text='Run', callback=self._calculateResults, grid=(row, 1))
        self.calculateButton.setFixedWidth(200)
        row += 1
        self.interactiveLabel = Label(self.mainWidget, 'Open Interactive Plots', grid=(row, 0))
        self.interactiveCheckBox = CheckBox(self.mainWidget, text='', checked=True, grid=(row, 1))
        row += 1
        self._topframe = Frame(self.mainWidget, showBorder=True, grid=(row, 0), setLayout=True, gridSpan=(1, 2))

        frow = 0
        self.referenceLabel = Label(self._topframe, 'Reference-Control Variance',
                                    textColour=None, textSize=None, bold=True, italic=True,
                                    grid=(frow, 0))

        frow += 1
        self.referenceResultLabel = Label(self._topframe, '', grid=(frow, 0))
        frow += 1
        self.controlLabel = Label(self._topframe, 'Control-Target Variance',
                                  textColour=None, textSize=None, bold=True, italic=True,
                                  grid=(frow, 0))
        frow += 1
        self.controlResultLabel = Label(self._topframe, '', grid=(frow, 0))
        row += 1
        self.exportButtons = ButtonList(self.mainWidget, texts=['Export Pdf Plots', 'Export Raw Data', 'Close'],
                                        callbacks=[self._exportPdf, self._exportRaw, self.reject], grid=(row, 0),
                                        gridSpan=(1, 2))

    def _pathChanged(self, *args):
        self._resultPlotPath = aPath(self.filePathW.getText())

    @staticmethod
    def _guessSelection(widget, prefix):
        toSelect = None
        sgTexts = widget.pulldownList.texts
        for text in sgTexts:
            pid = Pid(text)
            _id = pid.id
            prefix = prefix.split('_')[0]
            if len(prefix) > 0:
                fl = prefix[0]
                if _id.startswith(fl):
                    toSelect = text
                    continue
        if toSelect:
            widget.pulldownList.select(toSelect)

    def _calculateResults(self):
        if not self.project:
            return
        rsgPid = self.rsgp.getText()
        csgPid = self.csgp.getText()
        tsgPid = self.tsgp.getText()
        rsg = self.project.getByPid(rsgPid)
        csg = self.project.getByPid(csgPid)
        tsg = self.project.getByPid(tsgPid)
        isInteractive = self.interactiveCheckBox.get()
        if None in [rsg, csg, tsg]:
            showWarning('Missing Input', 'Ensure you selected all required SpectrumGroups')
            return

        df = _calculatePreScreeningReport(rsg.spectra, csg.spectra, tsg.spectra)
        self.resultDataFrame = df
        self._writeReportToLabels()
        if isInteractive:
            plt.close('all')
            fig = _getInspectionResultFigure(df)
            plt.show()

    def _writeReportToLabels(self):
        if self.resultDataFrame is None:
            return
        rResult, cResult = _calculateFinalScores(self.resultDataFrame)
        rcsResultMsg = rResult.get(mv.Similarity)[1]
        rcrResultMsg = rResult.get(mv.Ratio)[1]
        rcdistResultMsg = rResult.get(mv.Delta)[1]

        # Control
        ctsResultMsg = cResult.get(mv.Similarity)[1]
        ctrResultMsg = cResult.get(mv.Ratio)[1]
        ctdistResultMsg = cResult.get(mv.Delta)[1]
        msgRef = f''' 
        Similarities: {rcsResultMsg} 
        Ratios:        {rcrResultMsg}
        Distances:  {rcdistResultMsg}
        '''
        ## Control
        msgCtrl = f'''
        Similarities: {ctsResultMsg}
        Ratios:        {ctrResultMsg}
        Distances:   {ctdistResultMsg}
        '''
        self.referenceResultLabel.setText(msgRef)
        self.controlResultLabel.setText(msgCtrl)

    def _exportPdf(self):
        df = self.resultDataFrame
        if df is None:
            showWarning('No Results', 'Run the calculation first')
            return
        pdfFilename = f'{self.project.name}_pre-screening_report.pdf'
        outputPath = self._resultPlotPath / pdfFilename
        fType = 'PDF (*.pdf)'
        dialog = PDFFileDialog(parent=self, acceptMode='export', directory=self._resultPlotPath, fileFilter=fType)
        dialog._show()
        filePaths = dialog.selectedFiles()
        if filePaths and len(filePaths) > 0:
            outputPath = filePaths[0]

        with PdfPages(outputPath) as pdf:
            fig = _getInspectionResultFigure(df)
            fig.tight_layout()
            pdf.savefig(fig, dpi=300)
            showInfo('Saved', f'Report saved in {outputPath}')

    def _exportRaw(self):

        exportFilename = f'{self.project.name}_pre-screening_report{XLSX}'
        outputPath = self._resultPlotPath / exportFilename
        saveDialog = ExcelFileDialog(self.mainWindow,
                                     directory=self._resultPlotPath,
                                     fileFilter=XLSX,
                                     acceptMode='save'
                                     )
        saveDialog._show()
        if not (outputPath := saveDialog.selectedFile()):
            return
        if not str(outputPath).endswith(XLSX):
            outputPath += XLSX
        df = self.resultDataFrame
        df.to_excel(str(outputPath))
        showInfo('Saved', f'Report saved in {outputPath}')

    def _cleanupDialog(self):
        """Clean-up and unregister notifiers.
        """
        for ntfy in {self.csgp, self.rsgp, self.tsgp}:
            if ntfy:
                ntfy.unRegister()
        self.csgp = self.rsgp = self.tsgp = None


#=========================================================================================
# main
#=========================================================================================

def main():
    from ccpn.ui.gui.widgets.Application import TestApplication

    app = TestApplication()
    popup = PreScreeningInspectionPopup(mainWindow=None)
    popup.show()
    popup.raise_()
    app.start()


if __name__ == '__main__':
    main()
