; ModuleID = 'ptoas.hivm.official.vector'
source_filename = "ptoas.hivm.official.vector"

declare <256 x i1> @llvm.hivm.pset.b32(i32)

declare <64 x i32> @llvm.hivm.vdups.z.v64i32(i32, <256 x i1>, i32)

declare { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6), i32, i32, i32)

declare <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6), <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32>, i16, <256 x i1>)

declare <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32>, <64 x i32>, <256 x i1>)

declare ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32>, ptr addrspace(6), i32, i32, i32, <256 x i1>)

declare void @llvm.hivm.mem.bar.vv.all()

define void @__pypto_vf__select_short_history_13(ptr addrspace(6) %0, i32 %1) #0 {
  %3 = getelementptr i16, ptr addrspace(6) %0, i64 256
  %4 = getelementptr i32, ptr addrspace(6) %0, i64 24968
  br label %5

5:                                                ; preds = %aivscope.latch, %2
  %6 = phi i64 [ %35, %aivscope.latch ], [ 0, %2 ]
  %7 = icmp slt i64 %6, 1
  br i1 %7, label %8, label %36

8:                                                ; preds = %5
  %9 = call <256 x i1> @llvm.hivm.pset.b32(i32 0)
  %10 = getelementptr i16, ptr addrspace(6) %3, i64 0
  %11 = getelementptr i32, ptr addrspace(6) %4, i64 0
  %12 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 -1, <256 x i1> %9, i32 1)
  %13 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 127, <256 x i1> %9, i32 1)
  %14 = call <64 x i32> @llvm.hivm.vdups.z.v64i32(i32 %1, <256 x i1> %9, i32 1)
  br label %15

15:                                               ; preds = %20, %8
  %16 = phi i16 [ %33, %20 ], [ 0, %8 ]
  %17 = phi ptr addrspace(6) [ %23, %20 ], [ %10, %8 ]
  %18 = phi ptr addrspace(6) [ %32, %20 ], [ %11, %8 ]
  %19 = icmp slt i16 %16, 8
  br i1 %19, label %20, label %34

20:                                               ; preds = %15
  %21 = call { <128 x i16>, ptr addrspace(6) } @llvm.hivm.vldsx1.post.v128i16(ptr addrspace(6) %17, i32 128, i32 14, i32 1)
  %22 = extractvalue { <128 x i16>, ptr addrspace(6) } %21, 0
  %23 = extractvalue { <128 x i16>, ptr addrspace(6) } %21, 1
  %24 = bitcast <128 x i16> %22 to <64 x i32>
  %25 = call <256 x i1> @llvm.hivm.vcmp.lt.s.z.v64i32(<64 x i32> %24, <64 x i32> %14, <256 x i1> %9)
  %26 = call <64 x i32> @llvm.hivm.vshrs.s.x.v64i32(<64 x i32> %24, i16 7, <256 x i1> %9)
  %27 = call <64 x i32> @llvm.hivm.vand.x.v64i32(<64 x i32> %24, <64 x i32> %13, <256 x i1> %9)
  %28 = call <64 x i32> @llvm.hivm.vgather2.bc.v64s32(ptr addrspace(6) %0, <64 x i32> %26, <256 x i1> %25)
  %29 = call <64 x i32> @llvm.hivm.vshls.s.x.v64i32(<64 x i32> %28, i16 7, <256 x i1> %9)
  %30 = call <64 x i32> @llvm.hivm.vadd.s.x.v64i32(<64 x i32> %29, <64 x i32> %27, <256 x i1> %9)
  %31 = call <64 x i32> @llvm.hivm.vsel.v64i32(<64 x i32> %30, <64 x i32> %12, <256 x i1> %25)
  %32 = call ptr addrspace(6) @llvm.hivm.vstsx1.post.v64i32(<64 x i32> %31, ptr addrspace(6) %18, i32 256, i32 2, i32 1, <256 x i1> %9)
  call void @llvm.hivm.mem.bar.vv.all()
  %33 = add i16 %16, 1
  br label %15

34:                                               ; preds = %15
  br label %aivscope.latch

aivscope.latch:                                   ; preds = %34
  %35 = add i64 %6, 1
  br label %5, !llvm.loop !1

36:                                               ; preds = %5
  ret void
}

attributes #0 = { "target-cpu"="dav-c310-vec" "target-features"="+ATOMIC,+ArchV130,+AregRedefinable,+ArithmeticBf16,+AtomicForB8 ,+F8e4m3,+F8e5m2,+F8e8m0,+FFTSBlk,+Fp4e1m2x2,+Fp4e2m1x2,+LDExtRefine,+MOVX8,+SPR7bits,+SyncV,+dav-c310-vec" }

!llvm.module.flags = !{!0}
!hivm.annotations = !{}

!0 = !{i32 2, !"Debug Info Version", i32 3}
!1 = distinct !{!1, !2}
!2 = !{!"llvm.loop.aivector_scope"}
